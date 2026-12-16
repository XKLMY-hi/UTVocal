"""A small prior for optional noisy texture on an already pitched signal.

A frame-wise stochastic component follows the dry energy. Only the expected
spectral shape is learned. It cannot set a pitch or introduce a new note.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .dsp import BINS, FFT, HOP, SR, SpectralTransform, expand


FORMAT = "utvocal.texture.v1"
COUNT = 48
TREATMENTS = ("source", "population", "offset", "scalar", "local")
EXCITATIONS = ("white", "pulsed", "shelf")


def matrices():
    u = np.linspace(0., np.log1p(.5*SR/1200.), COUNT)
    bins = np.log1p(np.arange(BINS)*(SR/FFT)/1200.)
    interp = np.maximum(0., 1.-np.abs(bins[:, None]-u[None])/u[1])
    if not np.allclose(interp.sum(1), 1.) or (interp.sum(0) <= 0.).any():
        raise ValueError("Incomplete texture grid")
    return interp/interp.sum(0), interp.T


def fit(source, target, method):
    """Fit centered log-power shapes on parallel conditions."""
    x, y = (np.asarray(a, dtype=float) for a in (source, target))
    if (method not in TREATMENTS or x.ndim != 2 or y.shape != x.shape or len(x) < 3
            or x.shape[1] != COUNT or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Use paired finite texture shapes")
    x, y = x-x.mean(1, keepdims=True), y-y.mean(1, keepdims=True)
    before, after = x.mean(0), y.mean(0)
    a, b = x-before, y-after
    var = np.mean(a*a, axis=0)
    cov = np.mean(a*b, axis=0)
    avg = np.clip(cov.sum()/max(1.e-12, var.sum()), 0., 1.)
    if method == "source":
        return np.zeros(COUNT), np.ones(COUNT)
    if method == "local":
        diff = np.diff(np.eye(COUNT), axis=0)
        penalty = max(.01, float(var.mean()))
        h = np.diag(var+.25*penalty)+penalty*diff.T@diff
        retention = np.linalg.solve(h, cov+.25*penalty*avg).clip(0., 1.)
    else:
        retention = np.full(COUNT, dict(offset=1., population=0., scalar=avg)[method])
    return after-retention*before, retention


class Texture(SpectralTransform):
    def __init__(self, bias, gain, *, excitation="white"):
        super().__init__()
        offset, slope = (np.asarray(t, dtype=float) for t in (bias, gain))
        if (excitation not in EXCITATIONS or offset.shape != (COUNT,) or slope.shape != (COUNT,)
                or not np.isfinite(offset).all() or not np.isfinite(slope).all()
                or np.max(abs(offset)) > 32. or (slope < 0.).any() or (slope > 1.).any()):
            raise ValueError("Invalid texture prior")
        self.excitation = excitation
        compress, restore = matrices()
        self.register_buffer("compress", torch.tensor(compress, dtype=torch.float32))
        self.register_buffer("restore", torch.tensor(restore, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(offset, dtype=torch.float32))
        self.register_buffer("gain", torch.tensor(slope, dtype=torch.float32))
        hz = torch.arange(BINS, dtype=torch.float32)*(SR/FFT)
        self.register_buffer("shelf", .32+.68*((hz-650.)/1000.).clamp(0., 1.))

    @staticmethod
    def smooth(power):
        avg = F.avg_pool1d(power.transpose(1, 2), kernel_size=13, stride=1, padding=6, count_include_pad=False)
        return avg.transpose(1, 2)

    def shape(self, power):
        bands = power@self.compress
        scale = bands.mean(-1, keepdim=True)
        db = ((bands+1.e-9*scale).clamp_min(1.e-18)).log()
        return db-db.mean(-1, keepdim=True)

    @torch.inference_mode()
    def descriptors(self, audio):
        if audio.ndim != 2 or not audio.size(1) or audio.size(1) % HOP:
            raise ValueError("Use a batch of clips aligned to 5 ms frames")
        power = self.spectrum(audio).abs().square().mean(1)
        return self.shape(power)

    def component(self, wave, seed):
        power = self.spectrum(wave).abs().square()
        contour = self.bias+self.gain*self.shape(self.smooth(power))
        # Convert log power density into per-bin allocation. Control the total
        # stochastic power independently of the predicted spectral shape.
        bins = contour@self.restore
        target = torch.softmax(bins, -1)*power.sum(-1, keepdim=True)
        rng = torch.Generator(device=wave.device).manual_seed(seed)
        white = torch.randn(wave.shape, generator=rng, device=wave.device)
        if self.excitation != "pulsed":
            weight = 1.
            if self.excitation == "shelf":
                # Reserve the lower harmonics for pitch. Return any unused
                # power budget to the clean signal on the same frame.
                target = target*self.shelf.square()
                fraction = target.sum(-1, keepdim=True)/power.sum(-1, keepdim=True).clamp_min(1.e-14)
                weight = expand(fraction, wave.size(1)).squeeze(-1)
            return self.synthesize(self.spectrum(white)*(target*(8./3.)).sqrt()), weight
        # Low-rate amplitude fluctuations broaden existing harmonics. A
        # broadband branch keeps high-frequency energy possible even where
        # the dry signal has no support. Both corrections are bounded.
        pulse = torch.randn((len(wave), wave.size(1)//HOP, 1), generator=rng, device=wave.device)
        mod = self.spectrum(wave*expand(pulse, wave.size(1)).squeeze(-1))
        estimate = self.smooth(mod.abs().square())
        ratio = (target/estimate.clamp_min(1.e-12)).clamp_max(25.).sqrt()
        noise = self.spectrum(white)*(target*(8./3.)).sqrt()
        return self.synthesize(.8*ratio*mod+.6*noise), 1.

    @torch.inference_mode()
    def forward(self, audio, amount, *, seed=1471):
        """Add texture at the final sampling rate. Input shape B×samples.

        Amount is a per-frame amplitude fraction. Entirely silent 5 ms frames
        stay bitwise untouched. A local edit cannot change the random
        sequence elsewhere in a phrase of fixed length.
        """
        if (audio.ndim != 2 or not audio.size(0) or not audio.size(1) or audio.dtype != torch.float32
                or audio.device != self.bias.device or amount.device != audio.device
                or amount.shape != (len(audio), (audio.size(1)+HOP-1)//HOP)
                or amount.dtype != torch.float32 or not torch.isfinite(audio).all()
                or not torch.isfinite(amount).all() or (amount < 0.).any() or (amount > 1.).any()):
            raise ValueError("Expected a finite 48 kHz waveform and matching 5 ms controls in [0,1]")
        if not amount.any():
            return audio
        padded = F.pad(audio, (0, -audio.size(1) % HOP))
        texture, weight = self.component(padded, seed)
        alpha = expand(amount[..., None], padded.size(1)).squeeze(-1)
        # Exact all-zero frames, including rests, must remain silent.
        has_energy = padded.reshape(len(audio), -1, HOP).abs().amax(2) > 0.
        alpha = alpha*has_energy.repeat_interleave(HOP, 1)
        mixed = padded*(1.-weight*alpha.square()).clamp_min(0.).sqrt()+alpha*texture
        return torch.where(alpha == 0., padded, mixed)[:, :audio.size(1)]

    def save(self, path: Path, proof):
        path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(format=FORMAT, rate=SR, hop=HOP, excitation=self.excitation, proof=proof,
                      bias=self.bias.tolist(), gain=self.gain.tolist())
        with path.open("x", encoding="utf8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf8"))
        if (data.get("format") != FORMAT or data.get("rate") != SR or data.get("hop") != HOP
                or not isinstance(data.get("proof"), dict)):
            raise ValueError("Unknown texture prior format")
        return cls(data["bias"], data["gain"], excitation=data["excitation"]), data["proof"]
