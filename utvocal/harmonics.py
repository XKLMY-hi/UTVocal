"""Voiced-band replacement for the frozen pilot. No input audio at synthesis."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from .dsp import Block, FFT, HOP, SR, expand

FORMAT = "utvocal.harmonics.v1"
PARTIALS = 40
FEATURE_BINS = 144


def sample_bins(x, positions):
    """Linear interpolation on the last axis, extending endpoint values."""
    pos = positions.clamp(0, x.size(-1)-1)
    left = pos.long()
    right = (left + 1).clamp_max(x.size(-1)-1)
    fraction = (pos-left).to(x.dtype)
    return torch.lerp(x.gather(-1, left), x.gather(-1, right), fraction)


def confidence(params):
    # Smoothly hand back weakly periodic frames to the frozen reconstruction.
    return params[..., 24:] * ((params[..., 1:2] - .35) / .28).clamp(0, 1)


def features(spec, params):
    rms = torch.exp(5*params[..., :1]).clamp_min(1e-5)
    mag = spec[..., :FEATURE_BINS].abs() / rms
    return torch.cat([torch.log1p(mag*10)/4, params[..., :23]], -1)


def phase_track(hz, strength, length):
    """Integrate frequency, interpolating only between active pitch observations."""
    weight = expand(strength, length)
    f = expand(hz*strength, length) / weight.clamp_min(1e-6)
    return (f.double().cumsum(1) * (2*math.pi/SR)).remainder(2*math.pi).float()


def phase_offsets(model, spec, hz, strength, orders):
    """Demodulate the frozen decoder's harmonics around the source phase trajectory."""
    # Reanalyze to obtain overlap-consistent phase. Center time zero in the FFT.
    centered = model.spectrum(model.synthesize(spec))
    centered[..., 1::2] *= -1
    partials = sample_bins(centered, hz*orders*(FFT/SR))
    phase = phase_track(hz, strength, hz.size(1)*HOP)[:, HOP//2::HOP]
    offsets = torch.angle(partials) - phase*orders
    # Near spectral nulls the measured phase is undefined. Newly predicted
    # harmonics follow the fundamental there, instead of random leakage phases.
    magnitude = partials.abs()
    floor = .025*magnitude.amax(-1, keepdim=True)
    fallback = torch.where(magnitude[..., :1] > floor, offsets[..., :1], 0.)
    return torch.where(magnitude > floor, offsets, fallback*orders)


class HarmonicHead(nn.Module):
    """Predict magnitudes only. Target pitch directly drives the oscillator bank."""
    def __init__(self):
        super().__init__()
        self.register_buffer("orders", torch.arange(1, PARTIALS+1).float())
        self.net = nn.Sequential(nn.Linear(FEATURE_BINS + 24, 128),
                                 Block(128), Block(128), nn.LayerNorm(128),
                                 nn.Linear(128, PARTIALS))

    def forward(self, detail, cents):
        condition = torch.cat([detail, cents / 1200], -1)
        return self.net(condition) - self.orders.log() * 1.5

    def oscillator(self, detail, target, strength, rms, quadrature=None):
        return self.synthesize_partials(self(detail, target), target, strength, rms, quadrature)

    def synthesize_partials(self, log_amp, target, strength, rms, quadrature=None):
        """Keep the oscillator identical when comparing different magnitude predictors."""
        hz = 440 * torch.exp2(target / 1200)
        freq = hz * self.orders
        fade = ((6500 - freq)/1000).clamp(0, 1)
        amp = log_amp.clamp(-14, 4).exp() * fade
        amp = F.normalize(amp, dim=-1) * rms * math.sqrt(2)
        length = log_amp.size(1) * HOP
        phase = phase_track(hz, strength, length) * self.orders
        if quadrature is not None:
            # Interpolate quadratures, avoiding angle wrapping around +/- pi.
            real = expand(amp*strength*quadrature[0], length)
            imag = expand(amp*strength*quadrature[1], length)
            return (phase.cos()*real - phase.sin()*imag).sum(-1)
        return (phase.sin() * expand(amp*strength, length)).sum(-1)

    @staticmethod
    def residual(spec, strength):
        bins = torch.arange(spec.size(-1), device=spec.device) * (SR / FFT)
        low = ((6500 - bins)/1000).clamp(0, 1)
        return spec * (1 - strength*low)

    def render(self, model, spec, params, shift, *, lock_phase=False):
        strength = confidence(params)
        target = params[..., 23:24] + shift
        quadrature = None
        if lock_phase:
            original = 440 * torch.exp2(params[..., 23:24] / 1200)
            offsets = phase_offsets(model, spec, original, strength, self.orders)
            quadrature = offsets.cos(), offsets.sin()
        voice = self.oscillator(features(spec, params), target, strength,
                                torch.exp(5*params[..., :1]), quadrature)
        return model.synthesize(self.residual(spec, strength)) + voice
