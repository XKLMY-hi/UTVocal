"""Frame features shared by labeled phones and predicted Japanese score landmarks.

Inputs are symbols, interval edges and nominal note numbers. The final F0
curve has a separate path to the oscillator. No recordings, frame analysis,
level, voicing state or singer identifier are accepted here.
"""
from dataclasses import dataclass

import numpy as np

from .. import acoustic
from ..articulation import INITIALS
from ..dsp import HOP, SR
from ..vowel_prior import VOWELS
from .recordings import Phone


SYMBOLS = ("_", "breath", "?", *VOWELS, "N", "cl", *INITIALS[1:], "dy", "v", "l", *"AIUEO")
ALIASES = {"sil":"_", "pau":"_", "SP":"_", "br":"breath", "AP":"breath",
           "axh":"breath", "exh":"breath"}
REST, BREATH, UNKNOWN = range(3)
FIRST = SYMBOLS.index("a")
STOP = FIRST+len(VOWELS)
COUNT = len(SYMBOLS)
INDEX = {k:i for i, k in enumerate(SYMBOLS)}
PAD = 60


def symbol(name):
    return INDEX.get(ALIASES.get(name, name), UNKNOWN)


@dataclass(frozen=True)
class Sequence:
    tokens: np.ndarray
    features: np.ndarray
    midi: np.ndarray

    @property
    def state(self):
        return self.tokens[:, 1]

    @property
    def on(self):
        return self.state != REST

    @property
    def vowels(self):
        return (self.state >= FIRST) & (self.state < STOP)

    @property
    def pitch(self):
        return (self.midi.astype(np.float32)-69.)*100.


def registers(phones, events):
    """One nominal register per phone, from maximal written overlap.

    Antecedent consonants can precede a written note. In a gap use the
    nearer note. A phone spanning several notes gets one register here,
    never a replacement for the pitch trajectory used during synthesis.
    """
    grid = [e for e in events if e.midi is not None]
    if not grid or not phones or any(a.stop > b.start for a, b in zip(events, events[1:])):
        raise ValueError("Expected ordered, pitched note intervals")
    edges = np.asarray([(e.start, e.stop) for e in grid])
    result = []
    for phone in phones:
        duration = np.minimum(edges[:, 1], phone.stop)-np.maximum(edges[:, 0], phone.start)
        best = int(np.argmax(duration))
        result.append(int(round(grid[best].midi)))
    return np.asarray(result, dtype=np.int64)


def encode(phones, midi, n):
    """The length n is in frames. Use absolute centers, including pre-roll."""
    notes = np.asarray(midi)
    if (not phones or notes.shape != (len(phones),) or not np.issubdtype(notes.dtype, np.integer)
            or notes.min() < 0 or notes.max() > 127 or type(n) is not int or n <= 0
            or phones[0].start != 0 or any(a.stop != b.start for a, b in zip(phones, phones[1:]))
            or abs(n*HOP-phones[-1].stop) > SR//50):
        raise ValueError("Inconsistent phone timeline or note register")
    edges = np.asarray([0]+[p.stop for p in phones])
    ids = np.asarray([symbol(p.symbol) for p in phones])
    t = (np.arange(n)*HOP+HOP//2).clip(max=edges[-1]-1)
    k = np.searchsorted(edges, t, side="right")-1
    dur = np.diff(edges)/SR
    length = dur[k]
    before = (t-edges[k])/SR
    after = (edges[k+1]-t)/SR
    ratio = before/length
    neighbors = np.arange(-1, 2)+k[:, None]+1
    tokens = np.pad(ids, 1)[neighbors]
    padded_notes = np.pad(np.where(ids == REST, PAD, notes), 1, constant_values=PAD)
    bank = padded_notes[neighbors]
    center = bank[:, 1]
    values = [ratio, ratio*(1.-ratio), np.log(np.clip(length, .02, 2.)/.2)]
    padded_duration = np.pad(dur, 1)
    for j, distance in ((0, before), (2, after)):
        connected = tokens[:, j] != REST
        interval = np.clip((bank[:, j]-center)/6., -2., 2.)*connected
        values.extend([connected, connected*(tokens[:, j] == tokens[:, 1]), interval,
                       interval*np.exp(-distance/.06), np.minimum(distance/.12, 1.),
                       np.log(np.clip(padded_duration[neighbors[:, j]], .02, 2.)/.2)])
        values.extend(np.exp(-distance/tau) for tau in (.008, .020, .048, .120, .30))
    # Suppress context on silence. No note-specific data in rests.
    features = np.column_stack(values).astype(np.float32)
    features[tokens[:, 1] == REST] = 0.
    return Sequence(tokens, features, center)


FEATURES = 25


def aligned(phones, notes, n):
    return encode(phones, registers(phones, notes), n)


def proposed(items, marks, samples, *, lead=0):
    """Convert the host's predicted landmarks into an entirely synthetic phone grid."""
    _, _, onset, nucleus, finish, _ = acoustic.timeline(items, marks)
    total = samples+lead
    if (type(samples) is not int or samples < 1 or type(lead) is not int or lead < 0
            or onset[0]+lead < 0 or finish[-1] > samples):
        raise ValueError("The planned intervals must fit the output timeline")
    phones, notes = [], []
    cursor = 0

    def push(ending, label, pitch):
        nonlocal cursor
        end = int(ending)
        if end > cursor:
            phones.append(Phone(label, cursor, end))
            notes.append(pitch)
            cursor = end

    for item, a, b, end in zip(items, onset, nucleus, finish, strict=True):
        push(a+lead, "_", PAD)
        if item.initial:
            push(b+lead, item.initial, item.midi)
        push(end+lead, item.nucleus, item.midi)
    n = (total+HOP-1)//HOP
    # Match the exact center convention of acoustic.design on partial frames.
    # A center past the last sample of a sung note belongs to silence.
    push(n*HOP, "_", PAD)
    return encode(phones, notes, n)
