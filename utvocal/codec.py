"""Phase 0 conditional analysis and reconstruction. No singer conditioning yet."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import dct
from torch import nn

from .dsp import BINS, HOP, SR, DecoderProbe


def analyze(x):
    """Prototype 200 Hz controls. Each window is centered 120 samples into a hop."""
    if x.ndim != 1 or len(x) % (4 * HOP):
        raise ValueError("Input must be mono and padded to 960 samples")
    win = 2048
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (win-HOP)//2), win)[::HOP]
    rms = np.sqrt(np.mean(frames[:, 784:1264]**2, axis=1) + 1e-12)
    mag = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1))[:, :-1]
    bands = np.log(mag.reshape(len(frames), 64, 16).mean(2) + 1e-5)
    envelope = dct(bands, norm="ortho")[:, 1:17] / 16
    power = mag**2 + 1e-10
    flatness = []
    for b in np.split(power, [43, 171, 427], axis=1):
        flatness.append(np.exp(np.log(b).mean(1)) / b.mean(1))
    onset = np.maximum(np.diff(bands, axis=0, prepend=bands[:1]), 0).mean(1)
    # Rough normalized autocorrelation. No supervised or score F0 in this pilot.
    centered = frames - frames.mean(1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, n=4096))**2)
    ac = ac[:, 48:686] / (ac[:, :1] + 1e-8)
    lag = 48 + ac.argmax(1)
    periodicity = np.clip(ac.max(1), 0, 1)
    voiced = (periodicity > .35) & (rms > .004)
    cents = np.where(voiced, 1200 * np.log2(SR / lag / 440), 0)
    features = np.column_stack([np.log(rms)/5, periodicity, onset, envelope, *flatness])
    return np.column_stack([features, cents, voiced]).astype("float32")


class Pilot(DecoderProbe):
    """Reduced decoder, 4-frame packing, no per-voice reference G yet."""
    def __init__(self):
        super().__init__(width=128, depth=3)
        # No unused identity projection in the single-voice pilot.
        del self.identity
        self.encode_frames = nn.Sequential(nn.Linear(2*BINS+25, 96), nn.GELU())
        self.pack = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 32))
        self.unpack = nn.Sequential(nn.Linear(32, 192), nn.GELU(), nn.Linear(192, 128))
        # Smooth spectral preconditioning, independent of the input and the test set.
        self.register_buffer("scale", (1 + torch.arange(BINS)/12).float().pow(-1.25) * .32)

    def encode(self, wav, controls):
        spec = self.spectrum(wav) / self.scale
        inputs = torch.cat((spec.real, spec.imag, controls), -1)
        h = self.encode_frames(inputs)
        return self.pack(h.reshape(h.size(0), -1, 384))

    def components(self, z, controls, periodic, noise):
        """Return unscaled free, periodic and stochastic spectra for ablations."""
        b, n, _ = controls.shape
        latent = self.unpack(z).reshape(b, n, 32)
        h = self.blocks(self.stem(torch.cat((latent, controls), -1)))
        hr, hi, fr, fi, ng = self.head(h).chunk(5, -1)
        # Gate the harmonic source only. The other paths can operate with no F0.
        return (torch.complex(fr, fi), torch.complex(hr, hi) * periodic,
                F.softplus(ng - 4) * noise)

    def decode(self, z, controls, periodic, noise):
        free, tone, texture = self.components(z, controls, periodic, noise)
        return self.synthesize((free + tone + texture) * self.scale)

    @staticmethod
    def controls(params):
        return torch.cat((params[..., :23], params[..., 23:24]/1200, params[..., 24:]), -1)

    @torch.no_grad()
    def sources(self, params, generator=None):
        active = params[..., 24:]
        pitch = params[..., 23:24]
        gate = active * params[..., 1:2]
        tone = self.excite(pitch, gate)
        noise = torch.randn(tone.shape, device=tone.device, dtype=tone.dtype, generator=generator)
        return self.spectrum(tone), self.spectrum(noise)

    def prepare(self, wav, params):
        if wav.shape != (params.size(0), params.size(1)*HOP) or params.size(-1) != 25:
            raise ValueError("Waveform and controls must have matching lengths")
        return self.controls(params), *self.sources(params)

    def forward(self, wav, params):
        controls, periodic, noise = self.prepare(wav, params)
        return self.decode(self.encode(wav, controls), controls, periodic, noise)
