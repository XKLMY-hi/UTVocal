"""Add a bounded vowel contrast only where the enrollment has no oral evidence."""

import numpy as np

from . import timbre, voiceprint as vp


_VOWELS = len(timbre.VOWELS)
_ENV = timbre.ENVELOPE.stop
_WIDTH = timbre.BANDS.stop - 2


def _center(x):
    z = np.array(x, dtype=float, copy=True)
    z[..., :_ENV] -= z[..., :_ENV].mean(-1, keepdims=True)
    z[..., _ENV:] -= z[..., _ENV:].mean(-1, keepdims=True)
    return z


def _observed(encoder, vowel, pitch, effort, color, clips):
    # Reuse the enrollment input contract, including file identity validation.
    encoder.fit(vowel, pitch, effort, color, clips)
    v = np.asarray(vowel, dtype=int)
    expected = timbre.normalize(vp.basis(v, pitch, effort) @ encoder.prior)
    diff = timbre.normalize(color)[:, :_WIDTH] - expected[:, :_WIDTH]
    residual = _center(diff) * timbre.DB
    means = np.zeros((_VOWELS, _WIDTH))
    has = np.zeros(_VOWELS, dtype=bool)
    for j in np.unique(v):
        mask = v == j
        _, ids, counts = np.unique(
            np.asarray(clips)[mask], return_counts=True, return_inverse=True
        )
        means[j] = np.average(residual[mask], axis=0, weights=1.0 / counts[ids.ravel()])
        has[j] = True
    return means, has


def complete(
    encoder, voice, vowel, pitch, effort, color, clips, *, anchors, amount=1.0
):
    """Estimate unrecorded oral vowels from a pair of reference contrast tables.

    Each reference table has five rows in timbre.VOWELS order and 42 columns
    in dB (envelope and first ten power bands), relative to the same prior.
    The blend uses differences between the observed oral vowels, so a shared
    recording tilt cannot select an endpoint. Preserve the individual residual
    already in the voice and add just the missing contrast.

    The update preserves observed oral vowels at every pitch and effort.
    A nasal using only the shared intercept can move with the oral average.
    With fewer than two observed vowels there is no contrast to estimate.
    """
    if (
        not isinstance(encoder, vp.Encoder)
        or not isinstance(voice, vp.Voiceprint)
        or voice.prior_id != encoder.prior_id
    ):
        raise ValueError("Expected a voice and its matching encoder")
    data = np.asarray(anchors)
    if (
        data.shape != (2, _VOWELS, _WIDTH)
        or data.dtype.kind not in "fiu"
        or not np.isfinite(data).all()
        or np.max(np.abs(data.astype(float))) > 200.0
        or type(amount) not in (int, float)
        or not 0.0 <= amount <= 1.0
    ):
        raise ValueError("Expected a pair of finite dB tables and amount in [0, 1]")
    means, has = _observed(encoder, vowel, pitch, effort, color, clips)
    if amount == 0 or has.all() or has.sum() < 2:
        return voice

    def contrast(x):
        a = x[has, :_ENV]
        return a - a.mean(0)

    first, second = data.astype(float)
    direction = contrast(second - first)
    query = contrast(means - first)
    ratio = np.clip((direction * query).sum() / ((direction**2).sum() + 1e-8), 0.0, 1.0)
    table = (1 - ratio) * first + ratio * second
    step = table - table[has].mean(0)
    step = _center(16.0 * np.tanh(step / 16.0))
    step[has] = 0.0
    # Invert the oral rows of the basis once, without changing slopes or local registers.
    basis = vp.basis(np.arange(_VOWELS), 63.0, 0.0)[:, :_VOWELS]
    out = voice.coefficients.copy()
    out[:_VOWELS, :_WIDTH] += np.linalg.solve(basis, step) * (amount / timbre.DB)
    return vp.Voiceprint(voice.prior_id, out)
