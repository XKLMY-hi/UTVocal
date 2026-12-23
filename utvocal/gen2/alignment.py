"""Monotone offline alignment for optional phonetic supervision.

The caller supplies acoustic log scores, an ordered sequence of phones,
and possible frame indices for each internal boundary. Keep ambiguous
boundaries separate from supervision of the score or performance.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class Boundary:
    """Possible cut points between frames and additive scores for choosing them."""

    frames: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class Alignment:
    """Most likely segmentation plus exact marginal probabilities per internal cut."""

    cuts: np.ndarray
    score: float
    log_partition: float
    posterior: tuple[np.ndarray, ...]


def _real(x, shape):
    raw = np.asarray(x)
    if raw.shape != shape or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError("Expected finite scores of the requested shape")
    return raw.astype(np.float64)


def _indices(x, upper):
    a = np.asarray(x)
    if (
        a.ndim != 1
        or not a.size
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= upper).any()
    ):
        raise ValueError("Invalid index vector")
    return a.astype(np.intp)


def align(emissions, phones, boundaries, *, duration=None, minimum=None):
    """Maximize frame and cut scores for a complete sequence.

    emissions[t, k] is the score of phone k for frame t. K segments use K-1
    internal boundaries. A cut at index t belongs to the segment on its right.
    Optional duration rows are (mean, standard deviation) in frames, with a
    Gaussian penalty on segment length. Minimum lengths default to one frame.
    A zero minimum permits deletion, e.g. for a rest that may be absent.

    Work scales with the products of neighboring search window widths. The
    forward sum and the Viterbi path share the same duration constraints.
    No marginal is conditioned on the best path.
    """
    shape = np.shape(emissions)
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Expected a nonempty frames by classes matrix")
    values = _real(emissions, shape)
    n, classes = shape
    labels = _indices(phones, classes)
    k = len(labels)
    items = tuple(boundaries)
    if len(items) != k - 1:
        raise ValueError("One internal boundary is required between each pair")
    if minimum is None:
        minimum = np.ones(k, np.intp)
    lower = _indices(minimum, n + 1)
    if len(lower) != k or lower.sum() > n:
        raise ValueError("Impossible minimum durations")
    if duration is not None:
        duration = _real(duration, (k, 2))
        if (duration[:, 0] < 0).any() or (duration[:, 1] <= 0).any():
            raise ValueError("Invalid expected duration or uncertainty")
    cuts = [np.array([0])]
    scores = [np.zeros(1)]
    for boundary in items:
        if not isinstance(boundary, Boundary):
            raise ValueError("Expected a Boundary")
        x = _indices(boundary.frames, n + 1)
        if (np.diff(x) <= 0).any():
            raise ValueError("Boundary candidates must be strictly increasing")
        cuts.append(x)
        scores.append(_real(boundary.scores, x.shape))
    cuts.append(np.array([n]))
    scores.append(np.zeros(1))
    # A shared per-frame offset affects both absolute scores equally.
    offset = values.max(axis=1)
    prefix = np.vstack((np.zeros(classes), (values - offset[:, None]).cumsum(0)))

    def pair(i):
        left = cuts[i][:, None]
        right = cuts[i + 1][None, :]
        width = right - left
        label = labels[i]
        edge = prefix[right, label] - prefix[left, label] + scores[i + 1][None, :]
        if duration is not None:
            mean, sigma = duration[i]
            edge -= 0.5 * ((width - mean) / sigma) ** 2
        edge[width < lower[i]] = -np.inf
        return edge

    best = np.zeros(1)
    alpha = [best]
    pointers = []
    for i in range(k):
        edge = pair(i)
        joint = best[:, None] + edge
        pointers.append(joint.argmax(axis=0))
        best = joint.max(axis=0)
        alpha.append(logsumexp(alpha[i][:, None] + edge, axis=0))
    if not np.isfinite(best[0]) or not np.isfinite(alpha[-1][0]):
        raise ValueError("No feasible alignment with finite scores")

    total = alpha[-1][0]
    path = np.empty(k + 1, np.intp)
    path[-1] = n
    index = 0
    posterior = []
    suffix = np.zeros(1)
    for i in range(k - 1, -1, -1):
        index = pointers[i][index]
        path[i] = cuts[i][index]
        if i:
            suffix = logsumexp(pair(i) + suffix[None, :], axis=1)
            log_prob = alpha[i] + suffix
            posterior.append(np.exp(log_prob - logsumexp(log_prob)))
    base = offset.sum()
    return Alignment(
        path, float(best[0] + base), float(total + base), tuple(reversed(posterior))
    )
