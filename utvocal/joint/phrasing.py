"""Optional breathing proposals on connected Japanese notes.

Use the score to propose locations. A host can accept or veto any
proposal and override its duration. Breath is a phone in the acoustic
sequence, never an instruction to erase samples or move note boundaries.
"""

from dataclasses import dataclass
import json

import numpy as np
from scipy.special import expit

from .. import acoustic as am
from ..articulation import _ordered, Mora
from ..dsp import HOP, SR
from . import sequence as seq
from .recordings import Phone


FORMAT = "utvocal.breath.v1"
CONTEXTS = ("duration", "local", "context")
MINIMUM = .040


def mask(items):
    _ordered(items)
    return np.array([a.end == b.start for a, b in zip(items, items[1:])]+[False])


def features(items, mode):
    """Stateless features. Do not use measured timing or past observed breaths."""
    live = mask(items)
    start = np.asarray([m.start for m in items])/SR
    end = np.asarray([m.end for m in items])/SR
    dur = end-start
    n = len(items)
    i = np.arange(n)
    low = np.maximum.accumulate(np.where(np.r_[True, ~live[:-1]], i, 0))
    high = np.minimum.accumulate(np.where(live, n-1, i)[::-1])[::-1]
    following = np.minimum(i+1, high)
    previous = np.maximum(i-1, low)
    length = np.log(np.clip(dur/.4, .125, 6.))
    local = [length, np.tanh(2*length), np.clip(dur-.7, 0., 1.5)*2]
    if mode not in CONTEXTS:
        raise ValueError("Unknown breathing model")
    if mode == "duration":
        return np.column_stack(local)
    midi = np.asarray([m.midi for m in items])
    vowel = np.asarray([m.nucleus for m in items])
    attack = np.asarray([bool(m.initial) for m in items])
    for j in (previous, following):
        jump = ((midi[j]-midi)/5.).clip(-2., 2.)
        local.extend((length[j], np.tanh(length-length[j]), jump, abs(jump), jump == 0.,
                      attack[j], vowel == vowel[j]))
    age = end-start[low]
    remaining = end[high]-end
    local.extend((np.tanh(age/3.), np.tanh(remaining/3.), np.exp(-age), np.exp(-remaining)))
    if mode == "local":
        return np.column_stack(local)
    # Repeated note durations, not inferred meter. A longer note embedded in
    # an otherwise fast passage differs from a row of sustained notes.
    for side in (-1, 1):
        j = (i[:, None]+side*np.arange(1, 13)).clip(low[:, None], high[:, None])
        for width in (4, 12):
            part = j[:, :width]
            near = (part > i[:, None]) if side == 1 else (part < i[:, None])
            x = np.where(near, length[part], -np.inf)
            largest = np.where(near.any(1), np.max(x, 1), 0.)
            typical = (length[part]*near).sum(1)/np.maximum(near.sum(1), 1)
            local.extend([largest, typical, np.tanh(length-largest), np.tanh(length-typical)])
    elapsed = end-start[0]
    gaps = (start[1:]-end[:-1]).clip(0., 1.)
    local.extend([np.log1p(elapsed).clip(0., 3.), np.log1p(end[-1]-end).clip(0., 3.),
                  np.log1p(age).clip(0., 3.), np.log1p(remaining).clip(0., 3.),
                  np.full(n, np.tanh(gaps.sum()/max(1., end[-1]-start[0])*12.))])
    # Relative bar position on a small set of pulse lengths derived from
    # the score. Keep the measure origin independent of leading silence.
    pulse = np.median(dur)
    for period in (4, 8, 12, 16):
        angle = 2.*np.pi*elapsed/(pulse*period)
        local.extend((np.cos(angle), np.sin(angle)))
    return np.column_stack(local)


def width(mode):
    return features([Mora(0, SR, 60, "", "a")], mode).shape[1]


@dataclass(frozen=True)
class Model:
    mode: str
    weights: np.ndarray
    duration: np.ndarray
    threshold: float

    def __post_init__(self):
        if (self.weights.shape != (width(self.mode)+1,) or not np.isfinite(self.weights).all()
                or self.duration.shape != (2,) or not np.isfinite(self.duration).all()
                or type(self.threshold) not in (int, float) or not 0. < self.threshold <= 1.):
            raise ValueError("Invalid breath parameters")

    def probability(self, items):
        x = features(items, self.mode)
        return np.where(mask(items), expit(x@self.weights[1:]+self.weights[0]), 0.)

    def predict(self, items, marks, *, flags=None):
        """Return integer breath lengths in samples, counting back from next onset."""
        _, end, _, nucleus, finish, _ = am.timeline(items, marks)
        if flags is None:
            take = self.probability(items) >= self.threshold
        else:
            take = np.asarray(flags)
            if take.dtype != bool or take.shape != (len(items),) or (take & ~mask(items)).any():
                raise ValueError("Breath flags must address connected notes")
        duration = np.asarray([m.end-m.start for m in items])/SR
        offset = np.clip(self.duration[0]+self.duration[1]*duration, .10, .60)
        # The label describes time before the written end, not before the
        # next predicted consonant. Respect that consonant's pre-utterance.
        length = np.rint(offset*SR).astype(np.int64)+finish-end
        capacity = np.maximum(0, np.minimum((finish-nucleus)*2//3, finish-nucleus-round(.09*SR)))
        length = np.minimum(np.maximum(length, 0), capacity)
        return np.where(take & (length >= round(MINIMUM*SR)), length, 0)

    def save(self, path, proof):
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(format=FORMAT, mode=self.mode, weights=self.weights.tolist(),
                           duration=self.duration.tolist(), threshold=self.threshold, proof=proof),
                      f, indent=2, allow_nan=False, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError("Unknown breath file")
        return cls(d["mode"], np.asarray(d["weights"], float), np.asarray(d["duration"], float),
                   d["threshold"]), d["proof"]


def timeline(items, marks, samples, lengths, *, lead=0):
    """Keep all landmarks. Replace the end of selected vowels with a breath."""
    reference = seq.proposed(items, marks, samples, lead=lead)
    _, _, onset, nucleus, finish, _ = am.timeline(items, marks)
    tails = np.asarray(lengths)
    if (tails.shape != (len(items),) or not np.issubdtype(tails.dtype, np.integer)
            or np.any(tails < 0) or np.any(tails >= finish-nucleus)
            or np.any((tails != 0) & ~mask(items))):
        raise ValueError("Breath lengths must fit the connected vowel and leave its onset intact")
    if not tails.any():
        return reference
    phones, notes = [], []

    def add(stop, label, pitch):
        start = phones[-1].stop if phones else 0
        if stop > start:
            phones.append(Phone(label, start, int(stop)))
            notes.append(pitch)

    for m, a, b, c, tail in zip(items, onset, nucleus, finish, tails, strict=True):
        add(a+lead, "_", seq.PAD)
        if m.initial:
            add(b+lead, m.initial, m.midi)
        add(c+lead-int(tail), m.nucleus, m.midi)
        add(c+lead, "br", m.midi)
    n = len(reference.state)
    add(n*HOP, "_", seq.PAD)
    y = seq.encode(phones, notes, n)
    if not np.array_equal(y.on, reference.on) or not np.array_equal(y.midi, reference.midi):
        raise ValueError("Invalid breath insertion")
    return y
