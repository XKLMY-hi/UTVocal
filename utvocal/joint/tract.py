"""Pitch-conditioned observations of a pitch-independent, five-vowel timbre code.

The V2 analyst interpolates between harmonics. At high F0, many apparent
envelope bins come from just one harmonic. Account for that observation
operator when adapting the singer and when predicting a new register.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .. import analysis_v2 as ac
from ..timbre import centered
from ..vowel_prior import VOWELS


FORMAT = "utvocal.vowel_field.v1"
NOTES = np.asarray((42., 51., 60., 69., 78., 84.))
FREQ = np.asarray(ac.KNOTS, dtype=float)
N, K, B = len(FREQ), len(VOWELS), len(NOTES)
DB = 100./np.log(10.)
CENTER = np.eye(N)-1./N


def weights(grid, positions):
    """Linear interpolation, clamped outside the usable range."""
    i = np.searchsorted(grid, positions).clip(1, len(grid)-1)
    r = np.clip((positions-grid[i-1])/(grid[i]-grid[i-1]), 0., 1.)
    eye = np.eye(len(grid))
    return eye[i-1]+r[..., None]*(eye[i]-eye[i-1])


def checked(note):
    x = np.asarray(note, float)
    if not np.isfinite(x).all() or (x < 0.).any() or (x > 127.).any():
        raise ValueError("Expected finite MIDI register estimates")
    return x


def operator(note, *, harmonic=True):
    """Map a continuous log-spectrum approximation to a centered V2 envelope.

    The first partial extends to DC. A direction of constant log gain is
    unobservable. This is a linear approximation for stable, voiced frames,
    not a model of consonants, broad noise or irregular phonation.
    """
    p = checked(note)
    if not harmonic:
        return np.broadcast_to(CENTER, (*p.shape, N, N))
    f0 = 440.*np.exp2((p[..., None]-69.)/12)
    position = np.maximum(1., FREQ/f0)
    harmonic_hz = np.floor(position)*f0
    r = np.mod(position, 1.)[..., None]
    low, high = weights(FREQ, harmonic_hz), weights(FREQ, harmonic_hz+f0)
    result = low+r*(high-low)
    return result-result.mean(axis=-2, keepdims=True)


def design(note):
    return weights(NOTES, checked(note))


def zero_gain(x):
    return x-x.mean(-1, keepdims=True)


def validate(x, shape):
    data = np.asarray(x, float)
    if not np.isfinite(data).all() or data.shape != shape:
        raise ValueError(f"Expected a finite array of shape {shape}")
    return data


@dataclass(frozen=True)
class Prior:
    # A shared spectral response, additional vowel-specific variation and
    # correlated effects of changing contrast and shifting resonances.
    shared: float = 4.
    local: float = 4.
    noise: float = 3.
    stretch: float = .07
    contrast: float = .18

    def __post_init__(self):
        vals = np.asarray([self.shared, self.local, self.noise, self.stretch, self.contrast])
        if (not np.isfinite(vals).all() or not (0. <= vals).all()
                or self.noise < .1 or self.local < .1 or vals.max() > 100.):
            raise ValueError("Invalid spectral prior")

    def covariance(self, mean):
        # dB units. Correlation lengths widen in the upper partials.
        shape = validate(mean, (K, N))*DB
        distance = np.subtract.outer(np.log(FREQ+1500.), np.log(FREQ+1500.))
        smooth = np.exp(-.5*(distance/.23)**2)
        detail = np.exp(-.5*(distance/.085)**2)
        shared = .75*smooth+.25*detail
        local = .35*smooth+.65*detail+.04*np.eye(N)
        result = self.shared**2*np.tile(shared, (K, K))+self.local**2*np.kron(np.eye(K), local)
        slope = np.gradient(shape, np.log2(FREQ), axis=1)
        for direction, sigma in ((shape, self.contrast), (slope, self.stretch)):
            v = zero_gain(direction).ravel()
            result += sigma**2*np.outer(v, v)
        return result


@dataclass(frozen=True)
class Evidence:
    """Vowel-local normal equations for independent, pitch-tagged references."""
    gram: np.ndarray
    rhs: np.ndarray
    count: np.ndarray

    def __post_init__(self):
        validate(self.gram, (K, N, N))
        validate(self.rhs, (K, N))
        if (self.count.shape != (K,) or not np.issubdtype(self.count.dtype, np.integer)
                or np.any(self.count < 0) or np.any(self.gram[self.count == 0])
                or np.any(self.rhs[self.count == 0])):
            raise ValueError("Invalid coverage")

    def hide(self, vowel):
        if vowel not in tuple(VOWELS):
            raise ValueError("Unknown vowel")
        keep = np.arange(K) != VOWELS.index(vowel)
        return Evidence(self.gram*keep[:, None, None], self.rhs*keep[:, None], self.count*keep)


class Field:
    """Population and covariance parameters. Contains no per-training-singer vectors."""

    def __init__(self, curve, prior=Prior(), *, harmonic=True):
        self.curve = validate(curve, (K, B, N)).copy()
        if type(harmonic) is not bool or not isinstance(prior, Prior):
            raise ValueError("Unknown field configuration")
        self.curve.setflags(write=False)
        self.harmonic = harmonic
        self.prior = prior
        self.precision = np.linalg.inv(prior.covariance(self.curve[:, 2]))*prior.noise**2

    def predict(self, note, vowel, code=None):
        """Accept scalar or broadcastable register and vowel index arrays."""
        p, v = np.broadcast_arrays(checked(note), np.asarray(vowel))
        if not np.issubdtype(v.dtype, np.integer) or (v < 0).any() or (v >= K).any():
            raise ValueError("Unknown vowel index")
        base = np.einsum("...b,...bn->...n", design(p), self.curve[v])
        if code is not None:
            base += validate(code, (K, N))[v]
        return np.einsum("...ij,...j->...i", operator(p, harmonic=self.harmonic), base)

    def collect(self, note, vowel, envelope, weight=None):
        p = checked(note)
        v = np.asarray(vowel)
        if p.ndim != 1 or not p.size or v.shape != p.shape:
            raise ValueError("Expected paired source measurements")
        a = operator(p, harmonic=self.harmonic)
        b = centered(validate(envelope, (len(p), N)))-self.predict(p, v)
        w = np.ones_like(p) if weight is None else validate(weight, p.shape)
        if (w <= 0.).any():
            raise ValueError("References must have positive weights")
        gram = np.zeros((K, N, N))
        rhs = np.zeros((K, N))
        np.add.at(gram, v, w[:, None, None]*(a.swapaxes(1, 2)@a))
        np.add.at(rhs, v, w[:, None]*np.einsum("nij,ni->nj", a, b))
        return Evidence(gram, rhs, np.bincount(v, minlength=K))

    def prepare(self, references):
        ordered = sorted(references, key=lambda x:x.source)
        if not ordered or len({r.source for r in ordered}) != len(ordered):
            raise ValueError("Use independent vowel observations")
        data = self.collect([r.midi for r in ordered], [VOWELS.index(r.vowel) for r in ordered],
                            [r.envelope for r in ordered])
        return self.solve(data)

    def system(self, data):
        h = self.precision.copy().reshape(K, N, K, N)
        for i in range(K):
            h[i, :, i] += data.gram[i]
        return h.reshape(K*N, K*N)

    def solve(self, data):
        """Return the posterior mean on the latent frequency grid, all vowels."""
        if not isinstance(data, Evidence):
            raise ValueError("Expected vowel evidence")
        return zero_gain(np.linalg.solve(self.system(data), data.rhs.ravel()).reshape(K, N))

    def all_masks(self, data):
        """Return full and leave-one-vowel-out estimates for their own row.

        Removing one diagonal block from the normal equations permits solving
        all five deletion tasks with one large factorization. This shortcut is
        for evaluation only. Its answer must agree with complete exclusion.
        """
        cov = np.linalg.inv(self.system(data)).reshape(K, N, K, N)
        full = np.einsum("aibj,bj->ai", cov, data.rhs)
        block = cov[np.arange(K), :, np.arange(K)]
        lhs = np.eye(N)-block@data.gram
        rhs = full[..., None]-block@data.rhs[..., None]
        missing = np.linalg.solve(lhs, rhs)[..., 0]
        return zero_gain(full), zero_gain(missing)

    def save(self, path: Path, provenance):
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(format=FORMAT, harmonic=self.harmonic, prior=vars(self.prior), curve=self.curve.tolist(),
                           provenance=provenance), f, allow_nan=False, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("format") != FORMAT:
            raise ValueError("Expected a vowel field")
        return cls(data["curve"], Prior(**data["prior"]), harmonic=data["harmonic"]), data["provenance"]
