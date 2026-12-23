"""Separate voice identity from changes supported by the recorded registers.

Use only differences *within* an oral vowel to establish register or effort
variation. A single register supplies a mean but no evidence about a slope.
A shared response can fill the unsupported directions at enrollment time.
The returned speaker adapter has the ordinary portable representation.
"""

import numpy as np

from . import timbre, voiceprint as vp

_VOWELS = len(timbre.VOWELS)
_BINS = timbre.ENVELOPE.stop
# Offsets in the part of voiceprint.basis after its intercept and vowel contrasts.
_REGISTER = np.r_[0:5, 10 : vp.ROWS - _VOWELS]
_EFFORT = np.arange(5, 10)


def _evidence(vowel, pitch, effort, clips, uncertainty):
    v, p, e, files = (np.asarray(x) for x in (vowel, pitch, effort, clips))
    if (
        v.ndim != 1
        or not v.size
        or v.dtype.kind not in "iu"
        or (v >= _VOWELS).any()
        or any(a.shape != v.shape for a in (p, e, files))
        or files.dtype.kind not in "iufUS"
        or (files.dtype.kind == "f" and not np.isfinite(files).all())
        or (files.dtype.kind in "US" and any(not s.strip() for s in files))
    ):
        raise ValueError(
            "Expected a recording identity and controls for each oral vowel"
        )
    x = vp.basis(v, p, e)
    _, source = np.unique(files, return_inverse=True)
    _, groups, n = np.unique(
        source.ravel() * _VOWELS + v, return_inverse=True, return_counts=True
    )
    w = 1.0 / n[groups.ravel()]
    v = v.astype(int)
    w /= np.bincount(v, weights=w, minlength=_VOWELS)[v]
    w /= w.sum()
    means = []
    for k in range(_VOWELS):
        take = v == k
        if take.any():
            means.append(np.average(x[take], axis=0, weights=w[take]))
        else:
            # Reuse only the register and effort distribution for missing vowels.
            neutral = vp.basis(np.full(len(v), k), p, e)
            means.append(np.average(neutral, axis=0, weights=w))
    means = np.stack(means)
    contrast = vp.basis(np.arange(_VOWELS), 63.0, 0.0)[:, :_VOWELS]
    offset = np.linalg.solve(contrast, means[:, _VOWELS:])
    centered = x[:, _VOWELS:] - x[:, :_VOWELS] @ offset
    # A pitch layer cannot establish an effort contrast and vice versa.
    keep = np.zeros((centered.shape[1],) * 2)
    for subset in (_REGISTER, _EFFORT):
        u = centered[:, subset]
        values, vectors = np.linalg.eigh((u.T * w) @ u)
        values = values.clip(0.0)
        reliability = values / (values + uncertainty**2)
        keep[np.ix_(subset, subset)] = (vectors * reliability) @ vectors.T
    return contrast, means, offset, keep


def refine(
    voice,
    vowel,
    pitch,
    effort,
    clips,
    *,
    response=None,
    uncertainty=0.06,
    retention=1.0,
    amount=1.0,
):
    """Preserve observed mean color while regularizing unsupported modulation.

    response supplies one centered envelope slope per vowel, relative to
    the common prior, in the bounded register coordinate of voiceprint.basis.
    retention limits how much that slope can change the known identity.
    uncertainty sets the scale of supported variation in basis coordinates.
    """
    if (
        not isinstance(voice, vp.Voiceprint)
        or not 1.0e-8 <= uncertainty <= 1.0
        or not 0.0 <= retention <= 1.0
        or not 0.0 <= amount <= 1.0
    ):
        raise ValueError("Invalid voice or register controls")
    contrast, means, offset, keep = _evidence(vowel, pitch, effort, clips, uncertainty)
    original = voice.coefficients.astype(float)
    target = np.zeros_like(original)
    if response is not None:
        s = np.asarray(response)
        if (
            s.shape != (_VOWELS, _BINS)
            or s.dtype.kind not in "fiu"
            or not np.isfinite(s).all()
        ):
            raise ValueError("Expected one finite spectral response per oral vowel")
        slope = s.astype(float)
        slope -= slope.mean(-1, keepdims=True)
        identity = means @ original[:, :_BINS]
        identity -= identity.mean(-1, keepdims=True)
        aligned = (slope * identity).sum(-1) / ((identity * identity).sum(-1) + 0.01)
        slope -= retention * aligned[:, None] * identity
        target[_VOWELS : 2 * _VOWELS, :_BINS] = np.linalg.solve(contrast, slope)
    if amount == 0:
        return voice
    change = (np.eye(len(keep)) - keep) @ (target - original)[_VOWELS:]
    # Absorb the mean of every change into its vowel intercept with the
    # opposite sign. Predictions at the observed centroid stay invariant.
    out = original + amount * np.vstack((-offset @ change, change))
    return vp.Voiceprint(voice.prior_id, out)
