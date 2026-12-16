"""Frozen acoustic-control to residual-code inference for the score renderer."""
from dataclasses import dataclass
from pathlib import Path

import torch

from . import latent
from .analysis_v2 import BANDS, LIMITS
from .dsp import FFT
from .provenance import sha256


CHOICES = ("noise", "zero", "balanced", "mean", "gaussian", "flow2", "flow4", "flow8")
LEARNED = CHOICES[3:]


def balance(model, residual, params, count=1):
    """Project synthesized, carrier-free noise to its allowed spectral band energy."""
    onehot = torch.nn.functional.one_hot(model.index, len(LIMITS)-1).to(dtype=torch.float32)
    mask = model.support(params).square()@onehot/onehot.sum(0)
    target = torch.exp(params[..., BANDS]*10)*mask*(FFT*3/16)
    onehot[[0, -1]] *= .5
    floor = 1e-9+.001*target.mean(1, keepdim=True)
    for _ in range(count):
        current = model.spectrum(model.synthesize(residual)).abs().square()@onehot
        gain = ((target+floor)/(current+floor)).clamp(.25, 4.).pow(.425)
        residual = residual*gain.index_select(-1, model.index)
    return residual


@dataclass(frozen=True)
class Generated:
    codec_hash: str
    network: latent.Predictor
    kind: str
    fingerprint: str

    def __post_init__(self):
        expected = "flow" if self.kind.startswith("flow") else "gaussian"
        if (self.kind not in LEARNED or expected != self.network.config.kind
                or self.network.training):
            raise ValueError("Choose the matching trained predictor for the requested texture")

    @torch.inference_mode()
    def spectrum(self, codec, params, seed):
        if codec.checkpoint != self.codec_hash:
            raise ValueError("Cannot transfer residual predictions to another codec")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("Expected an unsigned 64 bit seed")
        length = params.shape[1]
        if length % 4:
            params = torch.cat((params, params[:, -1:].expand(-1, -length % 4, -1)), 1)
        n = int(self.kind[4:]) if self.kind.startswith("flow") else 1
        # Independent streams for latent draws and decoder noise. Both
        # restart at the same point on an edit with an unchanged score.
        z = self.network.predict(params, seed=seed ^ 0x72AD51C3,
                                 evaluations=n, mean=self.kind == "mean")
        return codec.residual(params, latent.pack(z), seed)[:, :length]


def load(codec, kind, predictor: Path | None):
    if kind not in CHOICES:
        raise ValueError("Unknown residual synthesis method")
    if (kind in LEARNED) != (predictor is not None):
        raise ValueError("Use --code-model exactly with mean, gaussian or flow textures")
    if predictor is None:
        return kind
    model, proof = latent.Predictor.load(predictor, codec)
    if proof.get("dry"):
        raise ValueError("Smoke-test weights are not for song rendering")
    return Generated(codec.checkpoint, model, kind, sha256(predictor))


@dataclass(frozen=True)
class Upper:
    """Optional upper-band periodicity synthesis, separate from resonance and breath."""
    codec_hash: str
    prior: torch.nn.Module
    fingerprint: str

    @classmethod
    def load(cls, codec, file: Path):
        from . import upper_prior
        prior, proof = upper_prior.Prior.load(file, codec)
        if proof.get("dry") is not False or proof.get("model") != sha256(Path(upper_prior.__file__)):
            raise ValueError("Use a verified upper estimator from the matching implementation")
        return cls(codec.checkpoint, prior, sha256(file))

    @torch.inference_mode()
    def apply(self, codec, params, spectrum, pitch):
        from . import upper_prior
        if self.codec_hash != codec.checkpoint or self.prior.training:
            raise ValueError("Unexpected upper model or codec")
        return upper_prior.apply(codec.model, params, spectrum, pitch, self.prior.predict(params))
