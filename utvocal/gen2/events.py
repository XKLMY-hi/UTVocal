"""A separate, opt-in breath lane on the sample clock of the rendered audio."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Kind(str, Enum):
    TAIL = "tail_exhale"
    INHALE = "inhale"


@dataclass(frozen=True)
class Breath:
    kind: Kind
    start: int
    stop: int
    anchor: int | None = None
    variant: str | None = None
    gain: float = 1.0

    def __post_init__(self):
        if (
            not isinstance(self.kind, Kind)
            or type(self.start) is not int
            or type(self.stop) is not int
            or not 0 <= self.start < self.stop
            or type(self.gain) not in (int, float)
            or not 0.0 <= self.gain <= 2.0
        ):
            raise ValueError("Invalid breath type, interval or gain")
        if self.kind is Kind.TAIL:
            if type(self.anchor) is not int or self.anchor < 0:
                raise ValueError("A tail must identify the preceding phrase")
        elif self.anchor is not None:
            raise ValueError("An inhale is a standalone note")
        if self.variant is not None and (
            not isinstance(self.variant, str) or not self.variant.strip()
        ):
            raise ValueError("Invalid variant")


def schedule(samples, spans, events=()):
    """Validate every event before generating any sound. Intervals are half open.

    Spans are actual occupied phrase ranges, including any pre-utterance.
    A tail must start at the end of its anchored phrase. An inhale owns a gap.
    """
    if type(samples) is not int or samples <= 0:
        raise ValueError("Expected a positive sample length")
    runs = tuple(spans)
    end = 0
    for start, stop in runs:
        if type(start) is not int or type(stop) is not int or not end <= start < stop <= samples:
            raise ValueError("Invalid or overlapping phrase spans")
        end = stop
    notes = tuple(events)
    if any(not isinstance(e, Breath) for e in notes):
        raise ValueError("Only explicit breath events are permitted")
    notes = tuple(sorted(notes, key=lambda e: e.start))
    cursor = last = 0
    for e in notes:
        if e.start < last or e.stop > samples:
            raise ValueError("Overlapping or out-of-bounds breath")
        while cursor < len(runs) and runs[cursor][1] <= e.start:
            cursor += 1
        if cursor < len(runs) and e.stop > runs[cursor][0]:
            raise ValueError("Breath collides with an occupied phrase")
        if e.kind is Kind.TAIL and (e.anchor >= len(runs) or e.start != runs[e.anchor][1]):
            raise ValueError("Tail does not follow the selected phrase")
        last = e.stop
    return notes


def render(samples, spans, events, synthesize):
    """No event means no callback, and exactly zero contribution on every sample."""
    notes = schedule(samples, spans, events)
    lane = np.zeros(samples, dtype=np.float32)
    for event in notes:
        if event.gain == 0.0:
            continue
        value = np.asarray(synthesize(event))
        if (
            value.shape != (event.stop - event.start,)
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
        ):
            raise ValueError("Expected one finite mono block per event")
        lane[event.start : event.stop] = value * event.gain
    if not np.isfinite(lane).all():
        raise ValueError("Nonfinite breath track")
    return lane
