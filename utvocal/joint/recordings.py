"""Common timeline conventions for immutable aligned source recordings.

Phones follow recorded time, events use the source's own note clock. They
are deliberately not snapped or warped onto one another. Only ordinary
notated data can be used for a score-only pitch prediction evaluation.
"""
from dataclasses import dataclass
import hashlib
import io
import re

import numpy as np
import soundfile as sf

from ..dsp import SR


@dataclass(frozen=True)
class Phone:
    symbol: str
    start: int
    stop: int

    def __post_init__(self):
        if (not self.symbol or self.symbol.strip() != self.symbol or type(self.start) is not int
                or type(self.stop) is not int or not 0 <= self.start < self.stop):
            raise ValueError("Expected a labeled positive phone interval")


@dataclass(frozen=True)
class Note:
    """A source note or rest. Continuation marks membership in the previous label group."""
    start: int
    stop: int
    midi: float | None
    continuation: bool = False

    def __post_init__(self):
        if (type(self.start) is not int or type(self.stop) is not int or not 0 <= self.start < self.stop
                or self.midi is not None and not 0 <= self.midi <= 127
                or type(self.continuation) is not bool):
            raise ValueError("Invalid musical event")


@dataclass(frozen=True)
class Recording:
    singer: str
    key: str
    song: str
    split: str
    source: str
    rate: int
    audio: np.ndarray
    phones: tuple[Phone, ...]
    notes: tuple[Note, ...]
    clock: str
    diagnostics: dict

    def check(self):
        if (not all(re.fullmatch("[a-zA-Z0-9_]+", k) for k in (self.singer, self.key, self.song))
                or not re.fullmatch("[a-f0-9]{64}", self.source)
                or self.split not in ("train", "valid", "test")
                or self.clock not in ("written", "derived", "absent")
                or self.rate not in (44100, SR) or self.audio.dtype != np.float32
                or self.audio.ndim != 1 or not np.isfinite(self.audio).all()
                or not self.rate <= len(self.audio) <= 300*self.rate
                or not 1.e-4 < np.max(np.abs(self.audio)) <= 1.
                or not self.phones or any(a.stop != b.start for a, b in zip(self.phones, self.phones[1:]))
                or self.phones[0].start != 0 or abs(self.phones[-1].stop-self.samples) > SR//100
                or bool(self.notes) != (self.clock != "absent")
                or any(a.stop > b.start for a, b in zip(self.notes, self.notes[1:]))):
            raise ValueError("Inconsistent recording, annotation clock or partition")

    @property
    def samples(self):
        return round(len(self.audio)*SR/self.rate)


def decode(raw, rate, subtype):
    with sf.SoundFile(io.BytesIO(raw)) as f:
        if (f.samplerate, f.channels, f.format, f.subtype) != (rate, 1, "WAV", subtype):
            raise ValueError("Unexpected waveform encoding")
        return f.read(dtype="float32")


def htk(lines):
    """Convert HTK endpoints with one rounding step on the absolute timeline."""
    result = []
    prev = 0
    for line in lines:
        a, b, p = line.split()
        lo, hi = int(a), int(b)
        if lo != prev:
            raise ValueError("Non-contiguous source labels")
        result.append(Phone(p, round(lo*SR/10_000_000), round(hi*SR/10_000_000)))
        prev = hi
    if not result:
        raise ValueError("No phones")
    return tuple(result)


def partition(keys, valid, test):
    """Stable, content-blind shuffle of complete song IDs, without splitting segments."""
    if len(set(keys)) != len(keys) or min(valid, test) < 1 or valid+test >= len(keys):
        raise ValueError("Invalid whole-song split")
    order = sorted(keys, key=lambda x:hashlib.sha256(("utvocal.song.v1/"+x).encode()).digest())
    return {k:("valid" if i < valid else "test" if i < valid+test else "train")
            for i, k in enumerate(order)}
