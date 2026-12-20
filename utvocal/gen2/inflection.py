"""Transfer short pitch gestures from a scored performance, without copying its melody."""

from dataclasses import dataclass, replace

import numpy as np

from . import performer as pc


@dataclass(frozen=True)
class Shape:
    """Attack and release in cents. Speed and anticipation are fractions of a written interval."""

    attack: float = 0.0
    release: float = 0.0
    speed: float = 0.0
    anticipation: float = 0.0

    def __post_init__(self):
        for value, limit in zip(
            (self.attack, self.release, self.speed, self.anticipation),
            (150.0, 150.0, 0.5, 0.4),
            strict=True,
        ):
            if type(value) not in (float, int) or not -limit <= value <= limit:
                raise ValueError("Invalid phrase gesture")


@dataclass(frozen=True)
class Statistics:
    """Only counts and sums of relative changes, in order of the four Shape fields."""

    count: tuple = (0, 0, 0, 0)
    total: tuple = (0.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        if (
            not isinstance(self.count, tuple)
            or not isinstance(self.total, tuple)
            or len(self.count) != 4
            or len(self.total) != 4
        ):
            raise ValueError("Expected four observations")
        for n, s, limit in zip(self.count, self.total, (120.0, 120.0, 0.45, 0.30), strict=True):
            if (
                type(n) is not int
                or not 0 <= n < 2**53
                or type(s) not in (float, int)
                or not abs(s) <= limit * n + 1.0e-6
                or (not n and s)
            ):
                raise ValueError("Invalid relative observations")

    def __add__(self, other):
        if not isinstance(other, Statistics):
            return NotImplemented

        def plus(u, v):
            return tuple(a + b for a, b in zip(u, v, strict=True))

        return Statistics(plus(self.count, other.count), plus(self.total, other.total))

    def suggest(self):
        return Shape(
            *(
                v / (n + extra) if n >= 3 else 0.0
                for n, v, extra in zip(self.count, self.total, (5, 5, 12, 12), strict=True)
            )
        )


def observe(notes, samples, cents, center, *, lead=0):
    """Compare a separately selected example with its score-only predicted center.

    Notes contain start and end sample positions and MIDI pitch. Samples are
    reliable voiced observations on the same clock before any leading padding.
    """
    events = np.asarray(notes)
    at, y, baseline = np.asarray(samples), np.asarray(cents, float), np.asarray(center, float)
    if (
        events.ndim != 2
        or not len(events)
        or events.shape[1] != 3
        or not np.issubdtype(events.dtype, np.integer)
        or at.ndim != 1
        or at.shape != y.shape
        or (at[1:] <= at[:-1]).any()
        or not np.issubdtype(at.dtype, np.integer)
        or (at < 0).any()
        or (abs(y) > 7000.0).any()
        or type(lead) is not int
        or lead < 0
        or baseline.ndim != 1
        or not len(baseline)
        or not np.isfinite(y).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("Expected a score, a pitch center and aligned voiced observations")
    a, b, key = events.astype(np.int64).T
    if (
        (a < 0).any()
        or (b <= a).any()
        or (a[1:] < b[:-1]).any()
        or (key < 0).any()
        or (key > 127).any()
        or b[-1] + lead > len(baseline) * pc.HOP
    ):
        raise ValueError("Invalid demonstration clock")
    if not len(at):
        return Statistics()
    clock = (np.arange(len(baseline)) + 0.5) * pc.HOP - lead
    expected = np.interp(at, clock, baseline)

    def gap(lo, hi):
        i, j = np.searchsorted(at, [lo, hi])
        if j - i < 3 or np.ptp(y[i:j]) > 450.0:
            return None
        diff = np.median(y[i:j]) - np.median(expected[i:j])
        return float(diff) if abs(diff) < 400.0 else None

    idx = (np.searchsorted(a, at, side="right") - 1).clip(0, len(a) - 1)
    interior = (at - a[idx] > 0.10 * pc.SR) & (b[idx] - at > 0.10 * pc.SR)
    offset = (y - expected)[interior]
    tuning = float(np.median(offset)) if len(offset) >= 20 else None
    if tuning is not None and abs(tuning) > 80.0:
        return Statistics()
    joined = np.r_[False, a[1:] == b[:-1], False]
    rows = [[] for _ in range(4)]

    def edge(which, x, z):
        if x is not None and z is not None:
            rows[which].append(float(np.clip(x - z, -120.0, 120.0)))

    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        if right - left >= 0.25 * pc.SR:
            if not joined[i]:
                edge(
                    0,
                    gap(left + 0.015 * pc.SR, left + 0.080 * pc.SR),
                    gap(left + 0.135 * pc.SR, left + 0.205 * pc.SR),
                )
            if not joined[i + 1]:
                edge(
                    1,
                    gap(right - 0.080 * pc.SR, right - 0.015 * pc.SR),
                    gap(right - 0.205 * pc.SR, right - 0.135 * pc.SR),
                )
        if joined[i] and min(right - left, left - a[i - 1]) >= 0.14 * pc.SR:
            interval = float(100 * (key[i] - key[i - 1]))
            if abs(interval) < 200.0:
                continue
            x = gap(left - 0.08 * pc.SR, left - 0.02 * pc.SR)
            z = gap(left + 0.02 * pc.SR, left + 0.08 * pc.SR)
            if x is not None and z is not None:
                rows[2].append(float(np.clip((z - x) / interval, -0.45, 0.45)))
                if tuning is not None:
                    rows[3].append(float(np.clip((0.5 * (x + z) - tuning) / interval, -0.30, 0.30)))
    return Statistics(tuple(map(len, rows)), tuple(float(sum(v)) for v in rows))


def apply(path, grid, shape):
    """Change only the center of a proposal before hand editing. No change to timing or loudness."""
    if (
        not isinstance(shape, Shape)
        or not isinstance(path, pc.Performance)
        or not isinstance(grid, pc.ScoreGrid)
        or not np.array_equal(path.active, grid.active)
        or path.pitch.shape != grid.age.shape
        or path.center.shape != path.pitch.shape
    ):
        raise ValueError("Incompatible grid or pitch trajectory")
    if shape == Shape():
        return path
    a, i, b = grid.neighbors[grid.index].T
    t = grid.age
    length = grid.duration[i]
    rem = length - t

    def smooth(z):
        z = np.clip(z, 0.0, 1.0)
        return z * z * (3.0 - 2.0 * z)

    def fade(x):
        return 1.0 - smooth((x - 0.05) / 0.09)

    delta = np.zeros(len(t), float)
    delta += shape.attack * fade(t) * (a == i) * smooth((length - 0.13) / 0.12)
    delta += shape.release * fade(rem) * (b == i) * smooth((length - 0.13) / 0.12)

    def join(before, after, rel):
        span = np.minimum(grid.duration[before], grid.duration[after])
        width = np.minimum(span * 0.48, 0.155)
        u = rel / width
        weight = 1.0 - smooth((abs(u) - 0.35) / 0.65)
        move = shape.anticipation + 0.5 * shape.speed * np.sin(
            np.clip(u * 3.1, -1.0, 1.0) * np.pi / 2.0
        )
        size = (grid.cents[after] - grid.cents[before]).clip(-600.0, 600.0)
        return weight * size * move * smooth((span - 0.07) / 0.1)

    delta += join(a, i, t) + join(i, b, -rem)
    delta = np.where(grid.active, delta.clip(-160.0, 160.0), 0.0)

    def adjust(x):
        y = pc._limit_steps((x + delta).clip(-6900.0, 5800.0), grid.active)
        return np.where(grid.active, y, x).astype(x.dtype)

    return replace(path, center=adjust(path.center), pitch=adjust(path.pitch))
