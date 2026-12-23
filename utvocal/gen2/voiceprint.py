"""A portable, fixed-size speaker adapter. Only enrollment ever sees takes.

A shared conditional prior explains vowel, effort and pitch-dependent variation.
Each adapter is a regularized update to that prior. An unobserved direction
retains the population default. No song clock, sample sequence or lookup table
is serialized. The basis ID prevents mixing incompatible population models.
"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from . import timbre

MAGIC = b"UTVC\x02\x01"
KNOTS = np.arange(45.0, 82.0, 6.0)
ROWS = 15 + len(KNOTS)
SHAPE = (ROWS, timbre.DIM)
SIZE = len(MAGIC) + 32 + 4 * ROWS * timbre.DIM + 32


def _contrasts():
    """Four orthogonal zero-sum contrasts for five vowels. N gets only the intercept."""
    h = np.zeros((6, 4))
    for k in range(1, 5):
        h[:k, k - 1] = 1.0
        h[k, k - 1] = -k
    return h / np.linalg.norm(h, axis=0)


_VOWEL = _contrasts()


def basis(vowel, pitch, effort):
    """Articulatory coordinates used at import and by the shared singing model."""
    v, p, e = np.broadcast_arrays(vowel, pitch, effort)
    if (
        v.dtype.kind not in "iu"
        or p.dtype.kind not in "fiu"
        or e.dtype.kind not in "fiu"
        or not ((v >= 0) & (v <= 5)).all()
        or not ((p >= 0) & (p <= 127)).all()
        or not ((e >= -1) & (e <= 1)).all()
    ):
        raise ValueError("Invalid vowel, register or vocal effort")
    p, e = p[..., None].astype(float), e[..., None].astype(float)
    c = _VOWEL[v]
    # Saturate extrapolation. Register varies continuously, even for missing layers.
    r = np.tanh((p - 63.0) / 15.0)
    kernels = np.exp(-0.5 * ((p - KNOTS) / 4.0) ** 2)
    return np.concatenate((np.ones_like(p), c, r, c * r, e, c * e, kernels), axis=-1)


def _matrix(x):
    a = np.asarray(x)
    if (
        a.shape != SHAPE
        or a.dtype.kind not in "fiu"
        or not (np.abs(a.astype(float)) <= 32).all()
    ):
        raise ValueError("Invalid voice coefficients")
    return np.frombuffer(a.astype("<f4").tobytes(), dtype="<f4").reshape(SHAPE)


@dataclass(frozen=True, eq=False)
class Voiceprint:
    prior_id: bytes
    coefficients: np.ndarray

    def __post_init__(self):
        if not isinstance(self.prior_id, bytes) or len(self.prior_id) != 32:
            raise ValueError("Missing prior identifier")
        object.__setattr__(self, "coefficients", _matrix(self.coefficients))

    def dumps(self):
        data = MAGIC + self.prior_id + self.coefficients.tobytes()
        return data + sha256(data).digest()

    @classmethod
    def loads(cls, data):
        if (
            not isinstance(data, bytes)
            or len(data) != SIZE
            or not data.startswith(MAGIC)
            or sha256(data[:-32]).digest() != data[-32:]
        ):
            raise ValueError("Invalid or damaged speaker adapter")
        pos = len(MAGIC)
        cells = np.frombuffer(data[pos + 32 : -32], dtype="<f4").reshape(SHAPE)
        return cls(data[pos : pos + 32], cells)


class Encoder:
    """Compile a reviewed voice group once. All fitting happens off the render path."""

    def __init__(self, prior):
        self.prior = _matrix(prior)
        self.prior_id = sha256(MAGIC + self.prior.tobytes()).digest()

    def fit(self, vowel, pitch, effort, color, clips):
        v = np.asarray(vowel)
        if v.ndim != 1 or not len(v) or v.dtype.kind not in "iu" or (v >= 5).any():
            raise ValueError("Supply at least one ordinary vowel")
        if any(np.shape(q) != v.shape for q in (pitch, effort, clips)):
            raise ValueError("Enrollment fields do not align")
        ids = np.asarray(clips)
        if (
            ids.dtype.kind not in "iufUS"
            or (ids.dtype.kind in "iuf" and not np.isfinite(ids).all())
            or (ids.dtype.kind in "US" and any(not c.strip() for c in ids))
        ):
            raise ValueError("Expected one recording identity per observation")
        y = timbre.normalize(color)
        if y.shape != (len(v), timbre.DIM):
            raise ValueError("Expected one spectral signature per observation")
        x = basis(v, pitch, effort)
        # A file votes once for each vowel, no matter how many aliases or cuts it contains.
        _, source = np.unique(clips, return_inverse=True)
        _, part, counts = np.unique(
            source.ravel() * 5 + v, return_inverse=True, return_counts=True
        )
        w = 1.0 / counts[part.ravel()]
        coverage = np.bincount(v.astype(int), weights=w, minlength=5)
        w /= np.sqrt(coverage[v])
        # A common identity effect remains estimable even from a single vowel.
        penalty = np.array(
            [0.035]
            + [0.42] * 4
            + [1.8]
            + [4.2] * 4
            + [1.3]
            + [3.0] * 4
            + [1.3] * len(KNOTS)
        )
        xt = x.T * w
        update = np.linalg.solve(xt @ x + np.diag(penalty), xt @ (y - x @ self.prior))
        return Voiceprint(self.prior_id, update)

    def enroll(self, bank, voice, *, layer=None, pin=None, syllable=None):
        """Explicit take/layer choices compile to separate, optional local overrides."""
        if pin is not None and not syllable:
            raise ValueError("A pinned take needs its intended syllable")
        rows = sorted(
            (
                r
                for r in bank.takes.values()
                if r.voice == voice
                and (layer is None or r.layer == layer)
                and (pin is None or (r.uid == pin and r.syllable == syllable))
            ),
            key=lambda r: r.uid,
        )
        if not rows:
            raise ValueError("No compatible source in this voice, layer or pin")
        return self.fit(
            [timbre.VOWELS.index(r.syllable[-1]) for r in rows],
            [r.pitch for r in rows],
            [0.0 if r.effort is None else r.effort for r in rows],
            [r.spectrum for r in rows],
            [r.clip for r in rows],
        )

    def stack(self, voices):
        group = tuple(voices)
        if not group or any(
            not isinstance(v, Voiceprint) or v.prior_id != self.prior_id for v in group
        ):
            raise ValueError("Wrong or missing voice adapter for this singing model")
        return np.stack([v.coefficients for v in group])
