"""Pitch-editable 48 kHz codec. Absolute-frequency envelope plus a masked neural residual."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .analysis_v2 import ACTIVE, BANDS, ENV, KNOTS, LEVEL, LIMITS, PITCH, STRENGTH
from .dsp import BINS, FFT, HOP, SR, Block, SpectralTransform, expand
from .harmonics import phase_track


FORMAT = "utvocal.codec.v2"
PHASE_ORDERS = 16


@dataclass(frozen=True)
class ModelConfig:
    width: int = 128
    depth: int = 4
    latent: int = 32
    encoder_depth: int = 2
    tokens_per_block: int = 1
    synthesis: str = "plain"
    condition_encoder: bool = True

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "condition_encoder":
                if type(value) is not bool:
                    raise ValueError("Expected a boolean encoder conditioning option")
                continue
            if name == "synthesis":
                if value not in ("plain", "anchored"):
                    raise ValueError("Unknown synthesis profile")
                continue
            if type(value) is not int or value < 1 or value > (16 if "depth" in name else 1024):
                raise ValueError(f"Invalid model configuration: {name}")
        if self.tokens_per_block not in (1, 2, 4) or self.latent % self.tokens_per_block:
            raise ValueError("Tokens must partition the four subframes and the latent channels")


def interpolate(values, knots, positions):
    """Piecewise linear interpolation with constant endpoint extension."""
    right = torch.searchsorted(knots, positions.contiguous()).clamp(1, len(knots)-1)
    left = right-1
    frac = ((positions-knots[left])/(knots[right]-knots[left])).clamp(0, 1)
    return torch.lerp(values.gather(-1, left), values.gather(-1, right), frac)


def strength(p):
    return p[..., STRENGTH:STRENGTH+1]*p[..., ACTIVE:ACTIVE+1]


def silence_gate(p):
    return ((torch.exp(p[..., LEVEL:LEVEL+1]*5)-1e-5)/9e-5).clamp(0, 1)


def lowpass(freq):
    return ((6500-freq)/1000).clamp(0, 1)


class Carrier(nn.Module):
    """Target frequency controls the oscillator. Optional phase references are frozen at import."""
    def __init__(self, anchored=False):
        super().__init__()
        self.anchored = anchored
        self.register_buffer("orders", torch.arange(1, 81, dtype=torch.float32))
        self.register_buffer("knots", torch.tensor(KNOTS, dtype=torch.float32))

    def profile(self, p, hz):
        freq = hz*self.orders
        return interpolate(p[..., ENV]*5, self.knots, freq)

    @torch.no_grad()
    def analyze_phase(self, wave, p):
        if not self.anchored:
            return None
        # Demodulate with the *source* trajectory, then discard that trajectory.
        # Reduce over a 200 ms span. Fast residual phase tracks perturb retuning.
        n = wave.size(1)
        gate = strength(p)
        hz = 440*torch.exp2(p[..., PITCH:PITCH+1]/1200)
        phase = phase_track(hz, gate, n)*self.orders[:PHASE_ORDERS]
        signal = wave[..., None]*expand(gate.square(), n)

        def project(basis):
            v = (signal*basis).reshape(len(wave), -1, HOP, PHASE_ORDERS).mean(2)
            return F.avg_pool1d(v.transpose(1, 2), 40, 4, 18, count_include_pad=False).transpose(1, 2)
        return torch.atan2(project(phase.cos()), project(phase.sin()))

    def quadrature(self, angles):
        if angles is None:
            return None
        # Interpolate unit vectors on the circle. Angle interpolation wraps at pi.
        return expand(torch.cat([angles.cos(), angles.sin()], dim=-1), 4*angles.shape[1])

    def forward(self, p, target, quadrature=None, *, gesture=None):
        hz = 440*torch.exp2(target/1200)
        freq = hz*self.orders
        profile = self.profile(p,hz) if gesture is None else gesture.profile(self,p,hz)
        weights = profile.clamp(-12, 1).exp()*lowpass(freq)
        # Only the energy below the crossover belongs to the harmonic branch.
        power = torch.exp(10*p[..., BANDS])
        total = power[..., :5].sum(-1, keepdim=True)+.5*power[..., 5:6]
        if self.anchored:
            # Only a band sum compensates the upper harmonics. Individual
            # partials still sample the envelope at the requested frequencies.
            high = ((freq-3800)/400).clamp(0, 1)
            w2 = weights.square()
            expected = (power[..., 4:5]+.5*power[..., 5:6])/total.clamp_min(1e-9)
            observed = (w2*high).sum(-1, keepdim=True)/w2.sum(-1, keepdim=True).clamp_min(1e-9)
            correction = ((expected+1e-7)/(observed+1e-7)).sqrt().clamp(.25, 4.)
            weights = weights*(1+high*(correction-1))
        if gesture is not None:
            weights = gesture.weights(weights,hz,self.orders)
        level = total.sqrt()
        gate = strength(p)
        amp = F.normalize(weights, dim=-1)*level*math.sqrt(2)*gate
        length = p.shape[1]*HOP
        phase = phase_track(hz, gate, length)
        # Limit temporary memory on 4 GB GPUs and keep a continuous phase across blocks.
        out = torch.zeros(phase.shape[:2], device=p.device, dtype=phase.dtype)
        offset = 0
        if quadrature is not None:
            if not self.anchored or quadrature.shape != (*p.shape[:2], 2*PHASE_ORDERS):
                raise ValueError("Invalid phase reference")
            offset = PHASE_ORDERS
            re, im = quadrature.chunk(2, -1)
            phi = phase*self.orders[:offset]
            bank = phi.sin()*expand(re, length)+phi.cos()*expand(im, length)
            out = (bank*expand(amp[..., :offset], length)).sum(-1)
        for order, partial in zip(self.orders[offset:].split(20), amp[..., offset:].split(20, dim=-1)):
            out = out+(torch.sin(phase*order)*expand(partial, length)).sum(-1)
        return out


class EditableCodec(SpectralTransform):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.carrier = Carrier(config.synthesis == "anchored")
        width = config.width
        channels = config.latent//config.tokens_per_block
        hidden = 4*width//config.tokens_per_block
        self.analysis = nn.Sequential(
            nn.Linear(2*BINS+PITCH, width), nn.GELU(),
            *(Block(width) for _ in range(config.encoder_depth)))
        self.pack = nn.Sequential(nn.Linear(hidden, 2*width), nn.GELU(), nn.Linear(2*width, channels))
        self.unpack = nn.Sequential(nn.Linear(channels, 2*width), nn.GELU(), nn.Linear(2*width, hidden))
        self.control = nn.Linear(PITCH, width)
        self.decoder = nn.Sequential(*(Block(width) for _ in range(config.depth)), nn.LayerNorm(width))
        self.spectrum_head = nn.Linear(width, 3*BINS)
        sizes = torch.diff(torch.tensor(LIMITS))
        index = torch.arange(len(sizes)).repeat_interleave(sizes)
        self.register_buffer("index", index)
        # Orthonormal rFFT, Hann time-domain sum of squares = FFT*3/8.
        self.register_buffer("scale", (FFT*3/16/sizes.float()).sqrt())
        self.register_buffer("low", lowpass(torch.arange(BINS, dtype=torch.float32)*(SR/FFT)))
        bands = F.one_hot(index, len(sizes)).float()
        bands[[0,-1]] *= .5
        self.register_buffer("band_map", bands, persistent=False)

    def support(self, p):
        # Prevent latent features from bypassing the commanded pitch on periodic frames.
        # For aperiodic material the learned path retains full spectral support.
        return 1-strength(p)*self.low

    def amplitude(self, p):
        return (torch.exp(p[..., BANDS]*5)*self.scale).index_select(-1, self.index)

    def encode_spectrum(self, spectrum, p):
        norm = spectrum*self.support(p) / self.amplitude(p).clamp_min(1e-6)
        # Full-record band scales can be tiny at truncated crop boundaries.
        # A single bin in a complete window is bounded by sqrt(bins per band).
        spectrum_features = torch.cat((norm.real, norm.imag), -1).clamp(-12, 12)
        extra = p[..., :PITCH]
        if not self.config.condition_encoder:
            # Identical weights and initialization for a paired experiment.
            # Keep the support mask and per-band normalization in both arms.
            extra = torch.zeros_like(extra)
        h = self.analysis(torch.cat((spectrum_features, extra), -1))
        blocks = h.size(1)//4
        codes = self.pack(h.reshape(h.size(0), blocks*self.config.tokens_per_block, -1))
        return codes.reshape(h.size(0), blocks, self.config.latent).float()

    def encode(self, wave, p):
        if wave.shape != (p.shape[0], p.shape[1]*HOP) or p.shape[1] % 4:
            raise ValueError("Expected 48 kHz audio with four frames per block")
        return self.encode_spectrum(self.spectrum(wave), p)

    def predict(self, z, p):
        # Z contains four ordered subframes. Never pass the original F0 into this path.
        tokens = z.reshape(len(z), z.shape[1]*self.config.tokens_per_block, -1)
        x = self.unpack(tokens).reshape(p.shape[0], p.shape[1], self.config.width)
        h = self.decoder(x+self.control(p[..., :PITCH]))
        real, imag, noise = self.spectrum_head(h).float().chunk(3, dim=-1)
        scale = self.amplitude(p)*self.support(p)
        free = torch.complex(real, imag)*scale
        stochastic = torch.sigmoid(noise-.7)*scale*math.sqrt(8/3)
        return free, stochastic

    def residual(self, z, p, noise):
        free, stochastic = self.predict(z, p)
        residual = free+stochastic*self.spectrum(noise)
        if self.carrier.anchored:
            power = self.spectrum(self.synthesize(residual)).abs().square()@self.band_map
            expected = torch.exp(10*p[..., BANDS])*(FFT*3/16)
            floor = 1e-9+.001*expected.mean(1, keepdim=True)
            gain = ((expected+floor)/(power+floor)).clamp(.25, 4.).pow(.425)
            # Only above 6.5 kHz. A full-band correction damaged narrow resonances.
            gain = torch.cat([torch.ones_like(gain[..., :6]), gain[..., 6:]], -1)
            residual = residual*gain.index_select(-1, self.index)
        return residual

    def render(self, residual, p, target, quadrature=None, *, gesture=None):
        voiced = self.carrier(p,target,quadrature,gesture=gesture)
        audio = voiced+self.synthesize(residual)
        return audio*expand(silence_gate(p), audio.shape[-1]).squeeze(-1)

    def decode(self, z, p, noise, target=None, *, quadrature=None):
        if target is None:
            target = p[..., PITCH:PITCH+1]
        return self.render(self.residual(z, p, noise), p, target, quadrature)

    def forward(self, wave, p, noise):
        q = self.carrier.quadrature(self.carrier.analyze_phase(wave, p))
        return self.decode(self.encode(wave, p), p, noise, quadrature=q)
