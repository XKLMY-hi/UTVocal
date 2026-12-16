"""Conditional generation of a missing 200 Hz residual stream for a frozen V2 codec.

These models consume only frame controls, with the explicit pitch channel removed.
The actual pitch curve stays on the oscillator. Training and inference both work
in coordinates whitened on *training crops only*.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn

from . import analysis_v2 as ac
from .dsp import Block


FORMAT = "utvocal.latent.v1"
CONDITIONS = ac.CHANNELS-1
TIME_BANDS = 4
HALF_PI = math.pi/2


def condition(p):
    if p.ndim != 3 or p.shape[-1] != ac.CHANNELS or not p.size(1):
        raise ValueError("Expected nonempty batches of V2 frame controls")
    return torch.cat((p[..., :ac.PITCH], p[..., ac.ACTIVE:ac.ACTIVE+1]), dim=-1)


def frames(codes):
    if codes.ndim != 3 or codes.size(2) % 4 or min(codes.shape) < 1:
        raise ValueError("Expected four ordered tokens per 20 ms code")
    return codes.reshape(codes.size(0), codes.size(1)*4, codes.size(2)//4)


def pack(values):
    if values.ndim != 3 or values.size(1) % 4 or min(values.shape) < 1:
        raise ValueError("Expected an integer number of 20 ms codes")
    return values.reshape(values.size(0), values.size(1)//4, 4*values.size(2))


@dataclass(frozen=True)
class Config:
    kind: str = "flow"
    channels: int = 64
    width: int = 128
    depth: int = 4

    def __post_init__(self):
        if (self.kind not in ("flow", "gaussian")
                or any(type(x) is not int for x in (self.channels, self.depth, self.width))
                or not 1 <= self.channels <= 256 or not 1 <= self.depth <= 16 or not 8 <= self.width <= 512):
            raise ValueError("Invalid latent predictor configuration")


class Coordinates(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer("center", torch.zeros(CONDITIONS))
        self.register_buffer("spread", torch.ones(CONDITIONS))
        self.register_buffer("mean", torch.zeros(channels))
        self.register_buffer("whiten", torch.eye(channels))
        self.register_buffer("restore", torch.eye(channels))

    @torch.no_grad()
    def fit(self, x, z, *, chunk=8192):
        if (x.ndim != 3 or z.ndim != 3 or x.shape[:2] != z.shape[:2] or x.size(-1) != self.center.numel()
                or z.size(-1) != self.mean.numel() or x.size(0)*x.size(1) < 2 or chunk < 1):
            raise ValueError("Mismatched or empty coordinate data")
        # Accumulate small matrices in double precision. Avoid materializing
        # a second copy of a full training set on a 4 GB accelerator.
        def moments(values, diagonal):
            width = values.shape[-1]
            total = torch.zeros(width, device=values.device, dtype=torch.float64)
            power = torch.zeros(width if diagonal else (width, width), device=values.device, dtype=torch.float64)
            values = values.reshape(-1, width)
            for part in values.split(chunk):
                h = part.double()
                total += h.sum(0)
                power += h.square().sum(0) if diagonal else h.T@h
            mean = total/len(values)
            cov = power/len(values)-(mean.square() if diagonal else torch.outer(mean, mean))
            if not torch.isfinite(cov).all() or not torch.isfinite(mean).all():
                raise ValueError("Nonfinite training observations")
            return mean, cov

        center, spread = moments(x, True)
        mean, covariance = moments(z, False)
        eigenvalues, basis = torch.linalg.eigh(covariance.cpu())
        std = eigenvalues.clamp_min(max(1.e-8, float(eigenvalues[-1])*1.e-5)).sqrt()
        self.center.copy_(center)
        self.spread.copy_(spread.clamp_min(1.e-6).sqrt())
        self.mean.copy_(mean)
        self.whiten.copy_((basis/std)@basis.T)
        self.restore.copy_((basis*std)@basis.T)

    def inputs(self, x):
        return ((x-self.center)/self.spread).clamp(-8., 8.)

    def targets(self, z):
        return (z-self.mean)@self.whiten

    def codes(self, values):
        return values@self.restore+self.mean


def path(z, noise, t):
    """Trigonometric interpolation with unit variance for independent unit inputs.

    The second return value is the derivative with respect to angle, not time.
    """
    angle = t*HALF_PI
    a, b = torch.cos(angle), torch.sin(angle)
    return a*noise+b*z, a*z-b*noise


class Predictor(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        self.coords = Coordinates(config.channels)
        self.input = nn.Linear(CONDITIONS, config.width)
        if config.kind == "flow":
            self.state = nn.Linear(config.channels, config.width, bias=False)
            self.clock = nn.Sequential(nn.Linear(2*TIME_BANDS, config.width), nn.SiLU(),
                                       nn.Linear(config.width, config.width))
            self.register_buffer("frequencies", HALF_PI*torch.arange(1., TIME_BANDS+1.))
        width = config.width
        size = config.channels*(2 if config.kind == "gaussian" else 1)
        self.net = nn.Sequential(*(Block(width) for _ in range(config.depth)), nn.LayerNorm(width),
                                 nn.Linear(width, size))
        # For a standard Gaussian target, zero velocity is already exact.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def velocity(self, context, state, t):
        angles = t*self.frequencies
        clock = self.clock(torch.cat((angles.sin(), angles.cos()), dim=-1))
        return self.net(context+self.state(state)+clock)

    def distribution(self, context):
        mu, log_variance = self.net(context).chunk(2, -1)
        return mu, log_variance.clamp(-6., 4.)

    def loss(self, x, z, *, rng):
        """Fit normalized targets. One sampled time per clip preserves temporal structure."""
        context = self.input(x)
        if self.config.kind == "gaussian":
            mu, lv = self.distribution(context)
            error = (z-mu).square()
            return error.mean()+.1*(error*torch.exp(-lv)+lv).mean()
        noise = torch.randn(z.shape, device=z.device, generator=rng)
        t = torch.rand((len(z), 1, 1), device=z.device, generator=rng)
        state, target = path(z, noise, t)
        return (self.velocity(context, state, t)-target).square().mean()

    def solve(self, context, noise, evaluations, *, solver="midpoint"):
        """Integrate dX/dθ = v on [0,π/2]. The budget counts network calls."""
        if (self.config.kind != "flow" or type(evaluations) is not int or not 1 <= evaluations <= 64
                or solver not in ("euler", "midpoint") or (solver == "midpoint" and evaluations % 2)):
            raise ValueError("Use a valid flow solver and an exact network evaluation budget")
        count = evaluations if solver == "euler" else evaluations//2
        h = HALF_PI/count
        state = noise
        for i in range(count):
            t = state.new_full((1, 1, 1), i/count)
            v = self.velocity(context, state, t)
            if solver == "midpoint":
                v = self.velocity(context, state+(.5*h)*v, t+.5/count)
            state = state+h*v
        return state

    @torch.inference_mode()
    def predict(self, p, *, seed=421, evaluations=None, solver="midpoint", mean=False):
        if p.device != self.coords.center.device or p.dtype != torch.float32 or type(mean) is not bool:
            raise ValueError("Predictor and FP32 controls must use the same device")
        context = self.input(self.coords.inputs(condition(p)))
        rng = torch.Generator(device=p.device).manual_seed(seed)
        noise = torch.randn((*p.shape[:2], self.config.channels), generator=rng, device=p.device)
        if self.config.kind == "flow":
            if mean:
                raise ValueError("The flow has no explicit conditional mean")
            values = self.solve(context, noise, evaluations, solver=solver)
        else:
            if evaluations not in (None, 1):
                raise ValueError("The Gaussian predictor uses one network evaluation")
            mu, lv = self.distribution(context)
            values = mu if mean else mu+torch.exp(.5*lv)*noise
        return self.coords.codes(values)

    def save(self, file: Path, proof):
        if not isinstance(proof, dict) or not proof.get("codec"):
            raise ValueError("Record the exact frozen codec fingerprint")
        with file.open("xb") as f:
            torch.save(dict(format=FORMAT, config=asdict(self.config), proof=proof, model=self.state_dict()), f)

    @classmethod
    def load(cls, file: Path, codec):
        state = torch.load(file, map_location="cpu", weights_only=True)
        if (not isinstance(state, dict) or state.get("format") != FORMAT
                or state.get("proof", {}).get("codec") != codec.checkpoint):
            raise ValueError("Latent predictor and frozen codec do not match")
        config = Config(**state["config"])
        if codec.model.config.tokens_per_block != 4 or config.channels*4 != codec.model.config.latent:
            raise ValueError("Wrong latent resolution")
        with torch.random.fork_rng(devices=[]):
            net = cls(config)
        net.load_state_dict(state["model"])
        if (not all(torch.isfinite(t).all() for t in net.state_dict().values())
                or (net.coords.spread <= 0.).any()):
            raise ValueError("Invalid latent predictor weights")
        return net.to(codec.device).eval(), state["proof"]
