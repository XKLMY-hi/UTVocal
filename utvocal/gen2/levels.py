"""Relative note accents on the predicted vowel clock, independent of vocal effort."""

from dataclasses import dataclass, field

import numpy as np

from . import diction as dc
from .performer import SR

POSITIONS = (0.15, 0.32, 0.50, 0.68, 0.85)
DIM = 1 + dc.DIM + 12 + 4 * len(dc.NUCLEI)


def inputs(notes, marks):
    """Arrange one design row per written syllable, with a score-relative key."""
    seq = tuple(notes)
    x = dc.inputs(seq)
    start = np.array([q.start for q in seq])
    stop = np.array([q.end for q in seq])
    key = np.array([q.midi for q in seq])
    vowel = np.eye(len(dc.NUCLEI))[[dc.NUCLEI.index(q.nucleus) for q in seq]]
    grid = np.asarray(marks)
    if grid.shape != (len(seq), 2) or not np.issubdtype(grid.dtype, np.signedinteger):
        raise ValueError("Expected pairs of predicted sample positions")
    on, land = grid.astype(np.int64).T
    finish = stop.copy()
    links = stop[:-1] == start[1:]
    finish[:-1] = np.where(links, on[1:], finish[:-1])
    if (
        np.any(on > land)
        or np.any(land >= finish)
        or np.any(finish[:-1] > on[1:])
        or np.any(on < start - SR)
        or np.any(land > start + SR)
    ):
        raise ValueError("Invalid onset or vowel boundary")
    d = np.log(((finish - land) / SR).clip(0.025, 2.0) / 0.30)
    key = ((key - np.median(key)) / 6.0).clip(-2.0, 2.0)
    width = np.minimum((land - on) / (0.1 * SR), 2.5)
    length = (stop - start) / SR
    i = np.arange(len(seq))
    first = np.maximum.accumulate(np.where(np.r_[False, links], 0, i))
    last = np.minimum.accumulate(np.where(np.r_[links, False], len(seq) - 1, i)[::-1])[::-1]
    elapsed = (start - start[first]) / SR
    left = (stop[last] - stop) / SR
    position = (elapsed + 0.5 * length) / (elapsed + length + left)
    arch = 4.0 * position * (1.0 - position)
    release = np.exp(-left / 0.24)
    attack = np.exp(-elapsed / 0.24)
    data = np.column_stack(
        [
            x,
            key,
            key**2,
            width,
            d,
            d**2,
            arch,
            attack,
            release,
            d * release,
            key * attack,
            key * release,
            width * attack,
            vowel * d[:, None],
            vowel * key[:, None],
            vowel * attack[:, None],
            vowel * release[:, None],
        ]
    ).astype("f")
    return np.column_stack((np.ones(len(seq)), data))


@dataclass(frozen=True, eq=False)
class Accents:
    """Linear predictor for a relative center and four changes from that center.

    The host supplies a projection. A zero projection gives a neutral proposal.
    Use a whole score when possible so all phrases share one level reference.
    """

    projection: np.ndarray = field(repr=False)

    def __post_init__(self):
        a = np.asarray(self.projection)
        if (
            a.shape != (DIM, len(POSITIONS))
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected a finite five-point projection")
        m = a.astype(np.float64, copy=True)
        m.flags.writeable = False
        object.__setattr__(self, "projection", m)

    def predict(self, notes, marks):
        y = inputs(notes, marks) @ self.projection
        if not np.isfinite(y).all():
            raise ValueError("Invalid predicted levels")
        values = y + y[:, 2:3]
        values[:, 2] = y[:, 2]
        return np.clip(values - np.median(values[:, 2]), -18.0, 12.0)


def edit(values, note, *, gain=0.0, slope=0.0):
    """Offset one note, with an optional dB change from the first to last vowel point."""
    src = np.asarray(values)
    if (
        src.ndim != 2
        or src.shape[1] != len(POSITIONS)
        or src.dtype.kind not in "fiu"
        or not ((src >= -30.0) & (src <= 30.0)).all()
        or type(note) is not int
        or not 0 <= note < len(src)
    ):
        raise ValueError("Expected one row per note and a valid note index")
    if any(type(v) not in (float, int) or not -12.0 <= v <= 12.0 for v in (gain, slope)):
        raise ValueError("Gain and slope must be within 12 dB")
    result = src.astype(np.float64, copy=True)
    ramp = (np.asarray(POSITIONS) - 0.5) / (POSITIONS[-1] - POSITIONS[0])
    result[note] += gain + slope * ramp
    if not (abs(result[note]) <= 30.0).all():
        raise ValueError("Edited level exceeds the host range")
    return result
