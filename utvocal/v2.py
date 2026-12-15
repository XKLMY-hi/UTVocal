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


@dataclass(frozen=True)
class ModelConfig:
    width: int = 128
    depth: int = 4
    latent: int = 32
    encoder_depth: int = 2

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 1 or value > (16 if "depth" in name else 1024):
                raise ValueError(f"Invalid model configuration: {name}")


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
    """Only the target frequency, envelope, periodicity and level reach the oscillator."""
    def __init__(self):
        super().__init__()
        self.register_buffer("orders", torch.arange(1, 81, dtype=torch.float32))
        self.register_buffer("knots", torch.tensor(KNOTS, dtype=torch.float32))

    def profile(self, p, hz):
        freq = hz*self.orders
        return interpolate(p[..., ENV]*5, self.knots, freq)

    def forward(self, p, target):
        hz = 440*torch.exp2(target/1200)
        weights = self.profile(p, hz).clamp(-12, 1).exp()*lowpass(hz*self.orders)
        # Only the energy below the crossover belongs to the harmonic branch.
        power = torch.exp(10*p[..., BANDS])
        level = (power[..., :5].sum(-1, keepdim=True)+.5*power[..., 5:6]).sqrt()
        gate = strength(p)
        amp = F.normalize(weights, dim=-1)*level*math.sqrt(2)*gate
        length = p.shape[1]*HOP
        phase = phase_track(hz, gate, length)
        # Limit temporary memory on 4 GB GPUs and keep a continuous phase across blocks.
        out = torch.zeros(phase.shape[:2], device=p.device, dtype=phase.dtype)
        for order, partial in zip(self.orders.split(20), amp.split(20, dim=-1)):
            out = out+(torch.sin(phase*order)*expand(partial, length)).sum(-1)
        return out


class EditableCodec(SpectralTransform):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.carrier = Carrier()
        width = config.width
        self.analysis = nn.Sequential(
            nn.Linear(2*BINS+PITCH, width), nn.GELU(),
            *(Block(width) for _ in range(config.encoder_depth)))
        self.pack = nn.Sequential(nn.Linear(4*width, 2*width), nn.GELU(),
                                  nn.Linear(2*width, config.latent))
        self.unpack = nn.Sequential(nn.Linear(config.latent, 2*width), nn.GELU(), nn.Linear(2*width, 4*width))
        self.control = nn.Linear(PITCH, width)
        self.decoder = nn.Sequential(*(Block(width) for _ in range(config.depth)), nn.LayerNorm(width))
        self.spectrum_head = nn.Linear(width, 3*BINS)
        sizes = torch.diff(torch.tensor(LIMITS))
        index = torch.arange(len(sizes)).repeat_interleave(sizes)
        self.register_buffer("index", index)
        # Orthonormal rFFT, Hann time-domain sum of squares = FFT*3/8.
        self.register_buffer("scale", (FFT*3/16/sizes.float()).sqrt())
        self.register_buffer("low", lowpass(torch.arange(BINS, dtype=torch.float32)*(SR/FFT)))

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
        h = self.analysis(torch.cat((spectrum_features, p[..., :PITCH]), -1))
        return self.pack(h.reshape(h.size(0), h.size(1)//4, -1)).float()

    def encode(self, wave, p):
        if wave.shape != (p.shape[0], p.shape[1]*HOP) or p.shape[1] % 4:
            raise ValueError("Expected 48 kHz audio with four frames per block")
        return self.encode_spectrum(self.spectrum(wave), p)

    def predict(self, z, p):
        # Z contains four ordered subframes. Never pass the original F0 into this path.
        x = self.unpack(z).reshape(p.shape[0], p.shape[1], self.config.width)
        h = self.decoder(x+self.control(p[..., :PITCH]))
        real, imag, noise = self.spectrum_head(h).float().chunk(3, dim=-1)
        scale = self.amplitude(p)*self.support(p)
        free = torch.complex(real, imag)*scale
        stochastic = torch.sigmoid(noise-.7)*scale*math.sqrt(8/3)
        return free, stochastic

    def residual(self, z, p, noise):
        free, stochastic = self.predict(z, p)
        return free+stochastic*self.spectrum(noise)

    def render(self, residual, p, target):
        voiced = self.carrier(p, target)
        audio = voiced+self.synthesize(residual)
        return audio*expand(silence_gate(p), audio.shape[-1]).squeeze(-1)

    def decode(self, z, p, noise, target=None):
        if target is None:
            target = p[..., PITCH:PITCH+1]
        return self.render(self.residual(z, p, noise), p, target)

    def forward(self, wave, p, noise):
        return self.decode(self.encode(wave, p), p, noise)
