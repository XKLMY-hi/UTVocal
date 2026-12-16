"""Numeric contract between a local score host and the 48 kHz renderer.

All note boundaries are relative to score zero. The placement origin in the
request is an integer absolute sample on the 48 kHz project clock. It can be
negative. No path in a host message is opened by the renderer.
"""
import numpy as np
from scipy.signal import resample_poly

from . import acoustic as am
from .articulation import from_score
from .dsp import SR, HOP
from .resampling import kernel
from .score import Note, Score


FORMAT = "utvocal.local.v1"
RATES = (44100, SR)
MAX_SAMPLES = 60*SR
MAX_NOTES = 2048
MAX_ORIGIN = 1 << 42


def integer(value, a, b):
    if type(value) is not int or not a <= value <= b:
        raise ValueError(f"Expected an integer between {a} and {b}")
    return value


def serialize(score):
    return dict(samples=score.samples, notes=[dict(lyric=n.lyric, midi=n.midi, start=n.start, end=n.end)
                                            for n in score.notes])


def parse(data):
    if not isinstance(data, dict) or set(data) != {"samples", "notes"}:
        raise ValueError("Expected a phrase with samples and notes")
    samples = integer(data["samples"], 1, MAX_SAMPLES)
    notes = data["notes"]
    if not isinstance(notes, list) or not 1 <= len(notes) <= MAX_NOTES:
        raise ValueError("Invalid note count")
    result = []
    end = 0
    for n in notes:
        if not isinstance(n, dict) or set(n) != {"lyric", "midi", "start", "end"}:
            raise ValueError("Expected a lyric, MIDI note and sample boundaries")
        name = n["lyric"]
        if not isinstance(name, str) or not 1 <= len(name) <= 96 or not name.isprintable():
            raise ValueError("Invalid lyric")
        start = integer(n["start"], end, samples-4)
        end = integer(n["end"], start+4, samples)
        result.append(Note(name, integer(n["midi"], 0, 127), start, end))
    value = Score(tuple(result), samples)
    from_score(value)
    return value


def editable(score, timing, lead):
    """Only write suggested pitch to predicted vowel spans, excluding attacks and rests."""
    items = from_score(score)
    marks = timing.predict(items)
    _, _, onset, nucleus, finish, _ = am.timeline(items, marks)
    if max(0, -int(onset[0])) != lead:
        raise ValueError("Host lead does not match the predicted onset")
    n = (score.samples+lead+HOP-1)//HOP
    centers = (np.arange(n)+.5)*HOP-lead
    k = np.maximum(0, np.searchsorted(nucleus, centers, side="right")-1)
    keep = (centers >= nucleus[k]) & (centers < finish[k])
    return keep.tolist()


def host_point(sample, rate):
    """Nearest absolute output sample. Round ties to even at positive and negative origins."""
    if type(rate) is not int or rate not in RATES:
        raise ValueError("Use 44.1 or 48 kHz")
    q, r = divmod(sample*rate, SR)
    return q+int(r*2 > SR or (r*2 == SR and q%2))


def place(audio, origin, lead, rate):
    """Resample once, preserving fractional alignment on the absolute host clock."""
    integer(origin, -MAX_ORIGIN, MAX_ORIGIN)
    if (not isinstance(audio, np.ndarray) or audio.ndim != 1 or not len(audio)
            or audio.dtype.kind != "f" or not np.isfinite(audio).all()):
        raise ValueError("Expected finite mono floating point samples")
    integer(lead, 0, len(audio)-1)
    first = origin-lead
    start = host_point(first, rate)
    stop = host_point(first+len(audio), rate)
    if stop <= start:
        raise ValueError("Phrase has no destination samples")
    if rate == SR:
        out = audio
    else:
        # Align to the nearest previous common sample, not to the start of
        # this phrase. This keeps adjacent phrases on the same FIR phase.
        block, offset = divmod(first, 160)
        values = resample_poly(np.pad(audio, (offset, 0)), 147, 160, window=kernel(160))
        i = start-block*147
        out = values[i:i+stop-start]
    out = np.ascontiguousarray(out, dtype="<f4")
    if len(out) != stop-start or not np.isfinite(out).all():
        raise ValueError("Nonfinite or incomplete host audio")
    return dict(rate=rate, origin=start, lead=host_point(origin, rate)-start, samples=len(out),
                encoding="f32le", channels=1), out
