"""Allocate optional vibrato over a whole score before rendering individual phrases."""

import numpy as np


def allocate(duration, priority, fraction, *, choices=None, minimum=0.65):
    """Return note choices ready for performer.perform(preference=1, density=None).

    Durations are in seconds. Higher priority wins, with score order breaking ties.
    Choices use the planner convention of -1 for automatic, 0 for straight and 1
    for forced vibrato. Pins are never charged against the automatic budget. Keep
    selected notes automatic so the planner can apply its lead-in and motion
    controls. Recompute from the original choices when the score or budget changes.
    """
    d, p = np.asarray(duration), np.asarray(priority)
    manual = np.full(d.shape, -1) if choices is None else np.asarray(choices)
    if (
        d.ndim != 1
        or not d.size
        or any(a.shape != d.shape or a.dtype.kind not in "iuf" for a in (d, p, manual))
        or not np.isfinite(d).all()
        or not np.isfinite(p).all()
        or not (d > 0).all()
        or not np.isin(manual, (-1, 0, 1)).all()
    ):
        raise ValueError(
            "Expected positive durations, finite priorities and one choice per note"
        )
    if (
        type(fraction) not in (int, float)
        or not 0.0 <= fraction <= 1.0
        or type(minimum) not in (int, float)
        or not 0.0 <= minimum < float("inf")
    ):
        raise ValueError(
            "Expected an automatic fraction in [0, 1] and a minimum in seconds"
        )
    # Compare at the precision of the score clock for exactly-on-threshold notes.
    limit = minimum
    if d.dtype.kind == "f":
        limit = (
            d.dtype.type(minimum) if minimum <= np.finfo(d.dtype).max else float("inf")
        )
    possible = np.flatnonzero((manual == -1) & (d >= limit))
    count = int(np.floor(len(possible) * fraction + 0.5))
    # Reverse both input and output to keep ties stable even for unsigned scores.
    order = possible[::-1][np.argsort(p[possible[::-1]], kind="stable")][::-1]
    output = np.where(manual == 1, 1, 0)
    output[order[:count]] = -1
    return output
