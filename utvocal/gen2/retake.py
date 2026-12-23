"""Regenerate selected pitch regions while retaining the editor's other work."""

from dataclasses import dataclass

import numpy as np

from .performer import HOP


@dataclass(frozen=True)
class Region:
    note: int
    start: float = 0.0
    end: float = 1.0

    def __post_init__(self):
        if (
            type(self.note) is not int
            or self.note < 0
            or any(type(t) not in (int, float) for t in (self.start, self.end))
            or not 0.0 <= self.start < self.end <= 1.0
        ):
            raise ValueError("Expected a nonempty interval on one note")


def select(notes, lead, frames, regions):
    """Regions follow written note time, not the pickup of an adjacent consonant."""
    if type(lead) is not int or lead < 0 or type(frames) is not int or frames <= 0:
        raise ValueError("Invalid pitch clock")
    times = (np.arange(frames) + 0.5) * HOP - lead
    result = np.zeros(frames, dtype=bool)
    for region in regions:
        if not isinstance(region, Region) or region.note >= len(notes):
            raise ValueError("Retake points to a missing note")
        n = notes[region.note]
        a, b = n.start + (n.end - n.start) * np.array([region.start, region.end])
        lo, hi = np.searchsorted(times, [a, b])
        if lo >= hi:
            raise ValueError("Retake does not contain a frame")
        result[lo:hi] = True
    return result


def merge(previous, proposed, selected, *, locked=None, fade=6):
    """Read the full-context proposal. Blend only inside unlocked islands.

    A retake is a curve edit. It does not splice waveforms, and does not imply
    that the waveform decoder has no context beyond the edited frames.
    """
    old, new, mask = map(np.asarray, (previous, proposed, selected))
    keep = np.zeros(mask.shape, bool) if locked is None else np.asarray(locked)
    if (
        old.ndim != 1
        or not len(old)
        or mask.dtype != bool
        or keep.dtype != bool
        or type(fade) is not int
        or fade < 0
        or any(a.shape != old.shape for a in (new, mask, keep))
        or any(
            a.dtype.kind != "f" or not ((a >= -6900) & (a <= 5800)).all()
            for a in (old, new)
        )
    ):
        raise ValueError("Invalid pitch edit")
    use = mask & ~keep
    result = old.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, use, False])).reshape(-1, 2)
    for a, b in edges:
        weight = np.ones(b - a)
        span = min(fade, (b - a) // 2)
        if span:
            u = (np.arange(span) + 1) / (span + 1)
            blend = u * u * (3 - 2 * u)
            if a:
                weight[:span] = blend
            if b < len(old):
                weight[-span:] = blend[::-1]
        result[a:b] = old[a:b] * (1 - weight) + new[a:b] * weight
    return result
