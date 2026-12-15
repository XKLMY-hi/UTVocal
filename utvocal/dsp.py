"""Shared spectral transforms and the original untrained timing probe."""
import math

import torch
from torch import nn
import torch.nn.functional as F

SR, HOP, FFT = 48000, 240, 1024
BINS, PAD = FFT // 2 + 1, (FFT - HOP) // 2


def expand(x, length):
    return F.interpolate(x.transpose(1, 2), size=length, mode="linear",
                         align_corners=False).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dw = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x):
        return x + self.ff(self.dw(x.transpose(1, 2)).transpose(1, 2))


class SpectralTransform(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(FFT))

    def spectrum(self, x):
        frames = F.pad(x, (PAD, PAD)).unfold(1, FFT, HOP)
        return torch.fft.rfft(frames * self.window, norm="ortho")

    def synthesize(self, spec):
        batch, frames, _ = spec.shape
        length = frames * HOP
        wave = torch.fft.irfft(spec, n=FFT, norm="ortho") * self.window

        def overlap(blocks):
            y = F.fold(blocks.transpose(1, 2), (1, length + 2 * PAD),
                       (1, FFT), stride=(1, HOP))
            return y[:, 0, 0, PAD:PAD + length]

        denom = overlap(self.window.square().expand(1, frames, -1))
        return overlap(wave) / denom.clamp_min(1e-7)


class DecoderProbe(SpectralTransform):
    def __init__(self, width=192, depth=6):
        super().__init__()
        self.stem = nn.Linear(32 + 23 + 2, width)
        self.identity = nn.Linear(256, width)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(depth)))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 5 * BINS))
        self.register_buffer("k", torch.arange(1, 9).float())

    def excite(self, cents, gate):
        length = cents.size(1) * HOP
        f = 440 * torch.exp2(expand(cents, length) / 1200)
        # This benchmark starts at phase zero. Use a carried phase for local edits.
        phase = (f.double().cumsum(1) * (2 * math.pi / SR)).remainder(2 * math.pi)
        fade = ((0.5 * SR - f * self.k) / (0.05 * SR)).clamp(0, 1)
        sines = torch.sin(phase.float() * self.k) * fade / self.k
        return (sines.sum(-1, keepdim=True) * expand(gate, length)).squeeze(-1)

    def forward(self, z, a, cents, active, g):
        n = a.size(1)
        x = torch.cat([expand(z, n), a, cents / 1200, active], -1)
        x = self.blocks(self.stem(x) + self.identity(g)[:, None, :])
        hr, hi, fr, fi, ng = self.head(x).chunk(5, dim=-1)
        source = self.excite(cents, active * a[..., 1:2])
        spec = torch.complex(hr, hi) * self.spectrum(source)
        spec = spec + torch.complex(fr, fi)
        spec = spec + F.softplus(ng) * self.spectrum(torch.randn_like(source))
        return self.synthesize(spec)
