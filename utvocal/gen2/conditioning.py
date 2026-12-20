"""Apply independently addressed note targets to a continuous acoustic prediction."""

import numpy as np

from . import timbre


def _smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def condition(frames, index, vowel, targets, *, amount=1.0, ramp=7, attacks=None, transition=20):
    """Translate the stable spectrum of each vowel without flattening its motion.

    Inputs use the 48 relative channels defined in timbre. Positions are note
    indices in time order, vowel excludes rests and consonants. Use amount=0
    to bypass a note. Optional attack spectra fade into the sustained targets
    over a fixed number of frames. Pitch and playback gain are never arguments.
    """
    x, y = np.asarray(frames), np.asarray(targets)
    j, use = np.asarray(index), np.asarray(vowel)
    if (
        x.ndim != 2
        or y.ndim != 2
        or not len(x)
        or not len(y)
        or x.shape[1] != timbre.DIM
        or y.shape[1] != timbre.DIM
        or j.shape != (len(x),)
        or not np.issubdtype(j.dtype, np.integer)
        or not np.issubdtype(x.dtype, np.floating)
        or j.min() < 0
        or j.max() >= len(y)
        or np.any(j[1:] < j[:-1])
        or use.dtype != bool
        or use.shape != j.shape
        or type(ramp) is not int
        or ramp < 1
        or type(transition) is not int
        or transition < 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid frame alignment or spectrum")
    gain = np.broadcast_to(np.asarray(amount, float), (len(y),))
    if not np.isfinite(gain).all() or np.any((gain < 0.0) | (gain > 1.0)):
        raise ValueError("Use a blend in [0,1] per note")
    t = timbre.normalize(y)
    entry = None if attacks is None else timbre.normalize(attacks)
    if entry is not None and entry.shape != t.shape:
        raise ValueError("Expected one onset target per note")
    z = timbre.normalize(x)
    out = x.copy()
    bounds = np.searchsorted(j, np.arange(len(t) + 1))
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if not gain[k]:
            continue
        ids = a + np.flatnonzero(use[a:b])
        if len(ids) < 4:
            continue
        # Keep an unmodified endpoint on either side, including short vowels.
        distance = np.minimum(ids - ids[0], ids[-1] - ids)
        width = min(float(ramp), (ids[-1] - ids[0]) * 0.25, float(distance.max()))
        anchor = z[ids[distance >= width]].mean(0, dtype=float)
        displacement = t[k] - timbre.normalize(anchor)
        alpha = gain[k] * _smooth(distance / width)
        interior = ids[1:-1]
        if entry is not None:
            onset = 1.0 - _smooth((interior - ids[0]) / transition)
            displacement = displacement + onset[:, None] * (entry[k] - t[k])
        out[interior] = timbre.normalize(z[interior] + alpha[1:-1, None] * displacement)
    return out
