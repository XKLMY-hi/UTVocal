"""Editor diagnostics for a compiled voice, independent of the synthesizer.

Each vowel has its own set of recorded pitch centers in MIDI semitones.
Missing entries are left missing even when the generator can sing the vowel.
The score's written pitch is the register coordinate. Effort, portamento and
vibrato do not select different recorded registers.
"""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from . import bank, timbre


@dataclass(frozen=True)
class Position:
    """Signed distances use the written key minus the nearest recorded center.

    outside is signed distance to the covered interval, zero inside. A note in
    a gap can have zero outside and still be distant from either recording.
    All three values are absent if the vowel has no measured pitch support.
    """

    nearest: float | None
    distance: float | None
    outside: float | None


def _pitch(value):
    if (
        type(value) not in (int, float)
        or not 0 <= value <= 127
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite MIDI key")
    return float(value)


@dataclass(frozen=True)
class Coverage:
    """Pitch centers in oral-vowel order. No samples, identities or spectra."""

    centers: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not isinstance(self.centers, (list, tuple)) or len(self.centers) != len(
            timbre.VOWELS
        ):
            raise ValueError("Expected one center list per oral vowel")
        entries = []
        for values in self.centers:
            if not isinstance(values, (list, tuple)):
                raise ValueError("Invalid center list")
            group = tuple(sorted({_pitch(p) for p in values}))
            entries.append(group)
        if not any(entries):
            raise ValueError("Empty register profile")
        object.__setattr__(self, "centers", tuple(entries))

    @classmethod
    def collect(cls, catalog, voice, *, layer=None, uid=None):
        """Summarize the selected voice or restrict to a layer or pinned take.

        Each file votes once within a named register and vowel. Multiple cuts
        of the same measured pitch contribute a single value to its file.
        Without a declared layer keep all distinct measured pitches, so two
        unlabelled registers never become one fictitious middle register.
        """
        if not isinstance(catalog, bank.Bank) or not isinstance(voice, str):
            raise ValueError("Select a voice from a reviewed bank")
        if any(q is not None and not isinstance(q, str) for q in (layer, uid)):
            raise ValueError("Invalid layer or take")
        centers = defaultdict(set)
        groups = defaultdict(lambda: defaultdict(set))
        for take in catalog.takes.values():
            if (
                take.voice != voice
                or (uid is not None and uid != take.uid)
                or (layer is not None and layer != take.layer)
            ):
                continue
            v = take.syllable[-1]
            if take.layer is None:
                centers[v].add(take.pitch)
            else:
                groups[v, take.layer][take.clip].add(take.pitch)
        for (v, _), files in groups.items():
            centers[v].add(
                float(np.median([np.median(tuple(x)) for x in files.values()]))
            )
        return cls(tuple(tuple(centers[v]) for v in timbre.VOWELS))

    def locate(self, vowel, midi):
        """Return distances for a written key. Equidistant centers favor the lower key."""
        if not isinstance(vowel, str) or len(vowel) != 1 or vowel not in timbre.VOWELS:
            raise ValueError("Expected one oral vowel")
        key = _pitch(midi)
        points = self.centers[timbre.VOWELS.index(vowel)]
        if not points:
            return Position(None, None, None)
        j = int(np.searchsorted(points, key))
        if j == 0 or (j < len(points) and points[j] - key < key - points[j - 1]):
            nearest = points[j]
        else:
            nearest = points[j - 1]
        return Position(
            nearest, key - nearest, key - min(points[-1], max(points[0], key))
        )
