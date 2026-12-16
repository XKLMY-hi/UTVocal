"""Estimate the periodic fraction of five upper bands from score-time controls.

Power is independent of the edited F0. Only the harmonic oscillator sees
the requested pitch. No reference phases or waveform are needed to render.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from . import analysis_v2 as ac, latent, upper_pitch as up
from .dsp import Block
from .v2 import strength


FORMAT = "utvocal.upper_prior.v1"
OUTPUTS = up.LAST-up.FIRST


@dataclass(frozen=True)
class Config:
    width: int = 64
    depth: int = 3

    def __post_init__(self):
        if (type(self.width) is not int or type(self.depth) is not int
                or not 8 <= self.width <= 256 or not 0 <= self.depth <= 12):
            raise ValueError("Invalid upper-band predictor size")


def gate(x):
    if x.ndim != 3 or x.size(2) != latent.CONDITIONS:
        raise ValueError("Expected controls with exactly the pitch coordinate removed")
    return x[..., ac.STRENGTH:ac.STRENGTH+1]*x[..., -1:]


class Prior(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        self.net = nn.Sequential(nn.Linear(latent.CONDITIONS, config.width),
                                 *(Block(config.width) for _ in range(config.depth)),
                                 nn.LayerNorm(config.width), nn.Linear(config.width, OUTPUTS))
        self.register_buffer("mean", torch.zeros(latent.CONDITIONS))
        self.register_buffer("scale", torch.ones(latent.CONDITIONS))
        self.register_buffer("fraction", torch.zeros(OUTPUTS))

    @torch.no_grad()
    def normalize(self, samples, chunk=128):
        """Streaming statistics and power baseline, from the training partition only."""
        if (samples.ndim != 3 or samples.size(-1) != latent.CONDITIONS+OUTPUTS
                or min(samples.shape) < 1 or chunk <= 0):
            raise ValueError("Empty or malformed upper training data")
        total, squares = 0., 0.
        energy, mass = 0., 0.
        for part in samples.split(chunk):
            x, y = part.double().split((latent.CONDITIONS, OUTPUTS), -1)
            w = gate(x)
            if (not torch.isfinite(part).all() or (y < 0.).any() or (y > w+1.e-5).any()
                    or (w > 1.).any() or (w < 0.).any()):
                raise ValueError("Invalid upper periodic energy")
            total += x.sum((0, 1))
            squares += x.square().sum((0, 1))
            energy += (w*y).sum((0, 1))
            mass += w.square().sum()
        if mass <= 0:
            raise ValueError("The training split has no voiced audio")
        n = samples.size(0)*samples.size(1)
        mu = total/n
        self.mean.copy_(mu)
        self.scale.copy_((squares/n-mu.square()).clamp_min(1.e-4).sqrt())
        self.fraction.copy_((energy/mass).clamp(0., 1.))

    def forward(self, x, *, constant=False):
        w = gate(x)
        if constant:
            return w*self.fraction
        z = ((x-self.mean)/self.scale).clamp(-6., 6.)
        return w*self.net(z).sigmoid()

    def loss(self, samples):
        """Emphasize audible bands, retaining positive weight in weak bands."""
        x, y = samples.split((latent.CONDITIONS, OUTPUTS), -1)
        q = x[..., ac.BANDS][..., up.FIRST:up.LAST]
        power = (q*10.).exp()
        w = .25+.75*power/(power+1.e-8)
        error = self(x)-y
        return (w*error.square()).sum()/(w*gate(x).square()).sum().clamp_min(1.)

    @torch.inference_mode()
    def predict(self, p, *, constant=False):
        return self(latent.condition(p), constant=constant)

    def save(self, file: Path, proof):
        if not isinstance(proof, dict) or not proof.get("codec"):
            raise ValueError("Record the codec fingerprint")
        with file.open("xb") as f:
            torch.save(dict(format=FORMAT, config=asdict(self.config), proof=proof, model=self.state_dict()), f)

    @classmethod
    def load(cls, file: Path, codec):
        state = torch.load(file, map_location="cpu", weights_only=True)
        if (not isinstance(state, dict) or state.get("format") != FORMAT
                or state.get("proof", {}).get("codec") != codec.checkpoint):
            raise ValueError("Upper prior and codec do not match")
        with torch.random.fork_rng(devices=[]):
            model = cls(Config(**state["config"]))
        model.load_state_dict(state["model"])
        if (not all(torch.isfinite(t).all() for t in model.state_dict().values())
                or (model.scale <= 0).any() or (model.fraction < 0).any() or (model.fraction > 1).any()):
            raise ValueError("Invalid upper-band coefficients")
        return model.to(codec.device).eval(), state["proof"]


def apply(model, p, spectrum, target, amount, *, sharpen=False):
    """Add upper harmonics only to an unpitched generated residual.

    Retain its own noise and lower bands. The voiced-only correction is
    made before the gesture stage. This is not a retuning function for
    already periodic residuals encoded from recordings.
    """
    sl = slice(ac.LIMITS[up.FIRST], ac.LIMITS[up.LAST])
    if (amount.shape != (*p.shape[:2], OUTPUTS) or target.shape != (*p.shape[:2], 1)
            or spectrum.shape != (*p.shape[:2], ac.LIMITS[-1]) or not spectrum.is_complex()):
        raise ValueError("Mismatched upper-band controls")
    original = spectrum[..., sl]
    tone = up.shaped(model, up.harmonic_lines(target, strength(p)), p)
    w = strength(p)
    fraction = amount.clamp(0., 1.).minimum(w)
    if sharpen:
        # Reduce low, uncertain harmonic fractions. The baseline is direct mixing.
        fraction = fraction*((fraction-.07)/.20).clamp(0., 1.)
    h = fraction.index_select(-1, model.index[sl]-up.FIRST)
    result = spectrum.clone()
    result[..., sl] = original*(1-h).sqrt()+tone*h.sqrt()
    return up.calibrate(model, p, sl, result, (h/.15).clamp(0., 1.))
