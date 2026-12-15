"""A score-only Japanese onset and vowel timing prior. All clocks are at 48 kHz."""

from dataclasses import dataclass
import json

import numpy as np

from .dsp import SR
from .japanese import phones
from .score import score_key


FORMAT = "utvocal.attacks.v1"
INITIALS = ("", *"k ky g gy s sh z j t ty ch ts d n ny h hy f b by p py m my y r ry w".split())
NUCLEI = tuple("aiueoN")
SAMPLES_PER_MS = SR//1000


@dataclass(frozen=True)
class Mora:
    start: int
    end: int
    midi: int
    initial: str
    nucleus: str

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.start, self.end, self.midi))
                or self.start < 0 or self.end-self.start < 4 or not 0 <= self.midi <= 127
                or self.initial not in INITIALS or self.nucleus not in NUCLEI):
            raise ValueError("Unsupported or malformed notated mora")


def from_score(score):
    items = []
    for note in score.notes:
        cv = phones(note.lyric)
        if cv is None:
            raise ValueError(f"Specify an unambiguous CV alias for {note.lyric!r}")
        items.append(Mora(note.start, note.end, note.midi, *cv))
    return tuple(items)


def _ordered(items):
    if not items or any(a.end > b.start for a, b in zip(items, items[1:])):
        raise ValueError("Expected a nonempty monophonic score")


def _manner(initial):
    if not initial:
        return 0
    if initial in ("n", "ny", "m", "my", "y", "w"):
        return 1
    if initial in ("r", "ry"):
        return 2
    if initial in ("s", "sh", "f", "h", "hy"):
        return 3
    if initial in ("z", "j", "ch", "ts", "ty"):
        return 4
    if initial in ("k", "ky", "p", "py", "t"):
        return 5
    return 6


def design(items):
    """No measured durations, F0, bank timing, singer identity or song identifier."""
    _ordered(items)
    start = np.array([v.start for v in items])
    end = np.array([v.end for v in items])
    pitch = np.array([v.midi for v in items])
    phones = np.array([INITIALS.index(v.initial) for v in items])
    vowels = np.array([NUCLEI.index(v.nucleus) for v in items])
    manner = np.array([_manner(v.initial) for v in items])
    duration = (end-start)/SR
    length = np.log(np.clip(duration/.4, .15, 6.))
    before = np.r_[False, end[:-1] == start[1:]]
    after = np.r_[before[1:], False]
    cols = [np.ones(len(start)), length, np.tanh(length), (pitch-65)/12, (phones != 0),
            (manner == 0)*length, np.exp(-duration/.15)]
    cols.extend(phones == i for i in range(1, len(INITIALS)))
    cols.extend(vowels == i for i in range(len(NUCLEI)))
    cols.extend(manner == i for i in range(7))
    for stride, adjacent in ((-1, before), (1, after)):
        j = np.clip(np.arange(len(items))+stride, 0, len(items)-1)
        interval = ((pitch[j]-pitch)/6).clip(-2., 2.)
        cols.extend([adjacent, adjacent*length, adjacent*length[j], adjacent*interval,
                     adjacent*abs(interval), adjacent*(interval == 0), adjacent*(phones[j] == 0),
                     adjacent*(vowels == vowels[j]), adjacent*(phones == phones[j])])
        for category in range(7):
            cols.extend((adjacent*(manner[j] == category), adjacent*(manner == category)))
        cols.extend(adjacent*(vowels[j] == i) for i in range(len(NUCLEI)))
    return np.stack(cols, axis=1).astype(np.float64)


CHANNELS = design([Mora(0, SR, 60, "", "a")]).shape[1]


def project(items, offsets_ms):
    """Bound the two landmarks without changing written ticks or overlapping other attacks.

    Both offsets are relative to the note's start. The leading consonant may
    precede time zero. The caller can prepend that amount of pre-roll.
    """
    _ordered(items)
    y = np.asarray(offsets_ms, dtype=float)
    if y.shape != (len(items), 2) or not np.isfinite(y).all():
        raise ValueError("Expected two finite offsets per note")
    out = []
    for i, (m, (a, b)) in enumerate(zip(items, y)):
        early = m.start-round(.220*SR)
        if i:
            prev = items[i-1]
            early = max(early, (prev.start+prev.end)//2 if prev.end == m.start else prev.end)
        late = min(m.start+round(.180*SR), m.start+(m.end-m.start-1)//2)
        width = min(round(.005*SR), max(1, (late-early)//2)) if m.initial else 0
        anchor = min(late, max(early+width, m.start+round(min(200., max(-240., b))*SAMPLES_PER_MS)))
        if m.initial:
            onset = min(anchor-width, max(early, anchor-round(.24*SR),
                                          m.start+round(min(200., max(-240., a))*SAMPLES_PER_MS)))
        else:
            onset = anchor
        out.append((onset, anchor))
    return np.asarray(out, dtype=np.int64)


@dataclass(frozen=True)
class Timing:
    weights: np.ndarray
    medians: np.ndarray

    def __post_init__(self):
        if (self.weights.shape != (CHANNELS, 2) or not np.isfinite(self.weights).all()
                or self.medians.shape != (len(INITIALS), 2) or not np.isfinite(self.medians).all()):
            raise ValueError("Invalid attack model coefficients")

    def predict(self, items):
        x = design(items)
        typical = self.medians[[INITIALS.index(v.initial) for v in items]]
        return project(items, typical+(x-x.mean(0)) @ self.weights)

    def preview(self, score):
        """Two score-relative landmarks for downstream acoustic prediction, without moving notes."""
        items = from_score(score)
        times = self.predict(items)
        return dict(format="utvocal.landmarks.v1", score_sha256=score_key(score), sample_rate=SR,
                    samples=score.samples, preroll=max(0, -int(times[0, 0])),
                    notes=[dict(start=m.start, end=m.end, midi=m.midi, initial=m.initial,
                                nucleus=m.nucleus, onset_sample=int(a), nucleus_sample=int(b))
                           for m, (a, b) in zip(items, times, strict=True)])

    def save(self, path, provenance):
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(format=FORMAT, weights=self.weights.tolist(), medians=self.medians.tolist(),
                           provenance=provenance),
                      f, allow_nan=False, indent=2)

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf8"))
        if (not isinstance(data, dict) or data.get("format") != FORMAT
                or not isinstance(data.get("weights"), list) or not isinstance(data.get("medians"), list)):
            raise ValueError("Unsupported attack model")
        return cls(np.asarray(data["weights"], dtype=float), np.asarray(data["medians"], dtype=float))
