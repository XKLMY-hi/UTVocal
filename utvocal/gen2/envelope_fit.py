"""Fit a portable vowel envelope with separate broad and fine spectral detail.

An optional shared log-frequency displacement ties the evidence across vowels.
Only the fitted envelope coefficients are kept. No reference length, source
identifiers, time series or extra inference operations are needed.
"""

import numpy as np
import torch

from . import resonance, timbre, voiceprint

BINS = timbre.ENVELOPE.stop
# Intercept, vowel, register, vowel-register, effort, vowel-effort, local register.
GROUPS = (
    (0,) + (1,) * 4 + (2,) + (3,) * 4 + (4,) + (5,) * 4 + (6,) * len(voiceprint.KNOTS)
)


def _projectors():
    # Orthogonal cosine modes on the envelope grid. The DC mode is excluded.
    j = np.arange(BINS, dtype=float) + 0.5
    cos = np.sqrt(2.0 / BINS) * np.cos(np.pi / BINS * np.outer(j, np.arange(BINS)))
    return np.stack([v @ v.T for v in np.split(cos[:, 1:], [3, 11], axis=1)])


def _statistics(encoder, vowel, pitch, effort, color, clips):
    x = voiceprint.basis(vowel, pitch, effort)
    y = timbre.normalize(color)[:, :BINS] - x @ encoder.prior[:, :BINS]
    v = np.asarray(vowel, dtype=int)
    # Repeated cuts of a single recording cannot get more votes than that file.
    _, src = np.unique(clips, return_inverse=True)
    _, part, counts = np.unique(
        src.ravel() * 5 + v, return_inverse=True, return_counts=True
    )
    w = 1.0 / counts[part.ravel()]
    w /= np.sqrt(np.bincount(v, weights=w, minlength=5)[v])
    xt = x.T * w
    return xt @ x, xt @ y


def _solve(gram, rhs, prior, penalties, shift_cost):
    """Batched ridge regression with a single shared displacement per voice."""

    def const(x):
        return torch.as_tensor(x, dtype=gram.dtype, device=gram.device)

    modes = const(_projectors())
    ridge = torch.diag_embed(penalties[:, list(GROUPS)])
    a = gram.unsqueeze(-3) + ridge
    b = rhs.unsqueeze(-3) @ modes
    update = torch.linalg.solve(a, b)
    if shift_cost is not None:
        derivative = const(resonance.directions()[0])
        tangent = (prior[..., :BINS] @ derivative).unsqueeze(-3) @ modes
        g = gram.unsqueeze(-3)
        # Eliminate the ordinary coefficients before estimating the common
        # direction. Tangent components already explained by local evidence
        # are only counted once.
        remainder = torch.linalg.solve(a, ridge @ tangent)
        axes = (-3, -2, -1)
        num = (remainder * b).sum(axes)
        den = (tangent * (g @ remainder)).sum(axes).clamp_min(0.0) + shift_cost
        shift = 0.08 * torch.tanh(num / (0.08 * den))
        update = update + shift[..., None, None, None] * remainder
    return update.sum(-3)


def fit(encoder, vowel, pitch, effort, color, clips, *, penalties, shift_cost=None):
    """Compile an ordinary Voiceprint with a frequency-dependent envelope fit.

    Supply positive penalties of shape (3, 7) for broad, medium and fine
    detail in the order given by GROUPS. Set a positive shift_cost to share
    resonance displacement between vowels, including missing ones.
    """
    weights = np.asarray(penalties)
    if (
        weights.shape != (3, 7)
        or weights.dtype.kind not in "fiu"
        or not np.isfinite(weights).all()
        or not (weights > 0).all()
    ):
        raise ValueError("Expected three sets of seven positive penalties")
    if shift_cost is not None and (
        type(shift_cost) not in (float, int)
        or not np.isfinite(shift_cost)
        or shift_cost <= 0
    ):
        raise ValueError("Expected a positive cost for shared frequency motion")
    original = encoder.fit(vowel, pitch, effort, color, clips)
    gram, rhs = _statistics(encoder, vowel, pitch, effort, color, clips)
    fitted = _solve(
        torch.tensor(gram, dtype=torch.float64),
        torch.tensor(rhs, dtype=torch.float64),
        torch.tensor(encoder.prior, dtype=torch.float64),
        torch.tensor(
            np.array(weights, dtype=np.float64, copy=True), dtype=torch.float64
        ),
        shift_cost,
    )
    out = original.coefficients.copy()
    out[:, :BINS] = fitted.numpy()
    return voiceprint.Voiceprint(original.prior_id, out)
