"""Apply independently addressed note targets to a continuous acoustic prediction."""

import numpy as np

from . import timbre


def _smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _gain(value, count):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.ndim > 1:
        raise ValueError("Use a blend in [0,1] per note")
    x = np.broadcast_to(raw.astype(float, copy=False), (count,))
    if not np.isfinite(x).all() or np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("Use a blend in [0,1] per note")
    return x


def condition(
    frames,
    index,
    vowel,
    targets,
    *,
    amount=1.0,
    ramp=7,
    attacks=None,
    transition=20,
    detail_amount=None,
):
    """Translate the stable spectrum of each vowel without flattening its motion.

    Inputs use the 48 relative channels defined in timbre. Positions are note
    indices in time order, vowel excludes rests and consonants. The envelope
    follows amount. Relative band energy and flatness follow detail_amount,
    defaulting to amount. Zero bypasses the corresponding channels exactly.
    Optional attack spectra fade into the sustained targets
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
    gain = _gain(amount, len(y))
    detail = gain if detail_amount is None else _gain(detail_amount, len(y))
    t = timbre.normalize(y)
    entry = None if attacks is None else timbre.normalize(attacks)
    if entry is not None and entry.shape != t.shape:
        raise ValueError("Expected one onset target per note")
    z = timbre.normalize(x)
    out = x.copy()
    bounds = np.searchsorted(j, np.arange(len(t) + 1))
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        if not gain[k] and not detail[k]:
            continue
        ids = a + np.flatnonzero(use[a:b])
        if len(ids) < 4:
            continue
        # Keep an unmodified endpoint on either side, including short vowels.
        distance = np.minimum(ids - ids[0], ids[-1] - ids)
        width = min(float(ramp), (ids[-1] - ids[0]) * 0.25, float(distance.max()))
        anchor = z[ids[distance >= width]].mean(0, dtype=float)
        displacement = t[k] - timbre.normalize(anchor)
        fade = _smooth(distance[1:-1] / width)
        alpha = (gain[k] * fade)[:, None]
        if gain[k] != detail[k]:
            alpha = np.broadcast_to(alpha, (len(fade), timbre.DIM)).copy()
            alpha[:, timbre.BANDS.start :] = (detail[k] * fade)[:, None]
        interior = ids[1:-1]
        if entry is not None:
            onset = 1.0 - _smooth((interior - ids[0]) / transition)
            displacement = displacement + onset[:, None] * (entry[k] - t[k])
        out[interior] = timbre.normalize(z[interior] + alpha * displacement)
        if not gain[k]:
            out[interior, timbre.ENVELOPE] = x[interior, timbre.ENVELOPE]
        if not detail[k]:
            out[interior, timbre.BANDS.start :] = x[interior, timbre.BANDS.start :]
    return out
