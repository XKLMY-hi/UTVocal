"""Single-track UST input, Japanese CV/VCV resolution and layout."""
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import math
import re

import numpy as np

from .dsp import HOP, SR
from .voicebank import MissingAlias, _lines, resolve_entry


@dataclass(frozen=True)
class Note:
    lyric: str
    midi: int
    start: int
    end: int


@dataclass(frozen=True)
class Score:
    notes: tuple[Note, ...]
    samples: int


def score_key(score):
    # Sample timing and lyrics determine correspondence. Pitch edits are separate.
    value = [SR, score.samples, [[n.lyric, n.midi, n.start, n.end] for n in score.notes]]
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf8")).hexdigest()


@dataclass(frozen=True)
class Unit:
    note: Note
    entry: dict
    start: int
    end: int
    fade_in: int
    fade_out: int


def read_ust(path: Path, encoding=None):
    """Read note timing including tempo overrides. Never execute UST tool paths."""
    lines, _ = _lines(path, encoding)
    return parse_ust(lines)


def parse_ust(lines, *, max_seconds=60):
    """Parse decoded UST text. Corpus readers can inspect longer scores before splitting."""
    if type(max_seconds) is not int or max_seconds < 1:
        raise ValueError("Expected a positive whole-second score limit")
    sections = []
    for raw in lines:
        line = raw.strip()
        if re.fullmatch(r"\[#.+\]", line):
            sections.append((line[2:-1], {}))
        elif sections and "=" in line:
            k, v = line.split("=", 1)
            sections[-1][1][k.strip()] = v.strip()
    notes = []
    bpm = 120.
    elapsed = 0.
    for name, fields in sections:
        if name == "TRACKEND":
            break
        if name != "SETTING" and not name.isdecimal():
            if name in ("PREV", "NEXT", "DELETE", "INSERT"):
                raise ValueError("Expected a full UST, not a plugin selection")
            continue
        if fields.get("Tempo"):
            bpm = float(fields["Tempo"])
        if not math.isfinite(bpm) or not 1 <= bpm <= 1000:
            raise ValueError(f"Invalid tempo in section {name}")
        if name == "SETTING":
            if fields.get("Tracks", "1") != "1":
                raise ValueError("Only single-track UST is supported")
            continue
        if not fields.get("Length") or not fields.get("Lyric"):
            raise ValueError(f"Missing Length or Lyric in section {name}")
        start = round(elapsed)
        elapsed += int(fields["Length"])*SR*60/(480*bpm)
        end = round(elapsed)
        if end <= start:
            raise ValueError(f"Invalid length in section {name}")
        lyric = fields["Lyric"]
        if lyric.upper() == "R":
            continue
        midi = int(fields.get("NoteNum", -1))
        if not 0 <= midi <= 127:
            raise ValueError(f"Invalid NoteNum in section {name}")
        notes.append(Note(lyric, midi, start, end))
    if not notes:
        raise ValueError("No singing notes in UST")
    if elapsed > SR*max_seconds:
        raise ValueError(f"This prototype handles phrases of up to {max_seconds} seconds")
    return Score(tuple(notes), round(elapsed))


VOWELS = {ch: vowel for vowel, chars in (
    ("a", "あかがさざただなはばぱまやらわぁゃゎ"),
    ("i", "いきぎしじちぢにひびぴみりゐぃ"),
    ("u", "うくぐすずつづぬふぶぷむゆるゔぅゅ"),
    ("e", "えけげせぜてでねへべぺめれゑぇ"),
    ("o", "おこごそぞとどのほぼぽもよろをぉょ"),
    ("n", "ん"),
) for ch in chars}


def hiragana(text):
    return "".join(chr(ord(c)-96) if "ァ" <= c <= "ヶ" else c for c in text)


def note_name(midi):
    return "C C# D D# E F F# G G# A A# B".split()[midi % 12] + str(midi//12-1)


def select(report, note, previous):
    lyric = note.lyric
    names = [lyric]
    if not lyric.startswith("?") and " " not in lyric and hiragana(lyric[-1]) in VOWELS:
        kana = hiragana(lyric)
        vowel = "-"
        if previous and previous.end == note.start:
            vowel = VOWELS.get(hiragana(previous.lyric[-1]), "-")
        names = [f"{vowel} {kana}", lyric, kana, f"- {kana}"]
    for alias in dict.fromkeys(names):
        try:
            if alias.startswith("?"):
                return resolve_entry(report, alias[1:])
            return resolve_entry(report, alias, note_name(note.midi))
        except MissingAlias:
            pass
    raise MissingAlias(f"Missing {lyric!r} at {note.start/SR:.3f}s, tried {names}")


def layout(score, report, *, complete_cv=False):
    """Anchor preutterance at each note. Compress lead-ins before short notes."""
    resolve = select
    if complete_cv:
        from .completion import Completer
        resolve = Completer()
    rows = []
    previous = None
    for note in score.notes:
        item = resolve(report, note, previous)
        pre = max(0, round(item["preutterance_ms"] * SR/1000))
        lead = pre
        connected = previous is not None and previous.end == note.start
        if connected:
            lead = min(pre, (previous.end-previous.start)//2)
        elif previous:
            lead = min(pre, note.start-previous.end)
        start = note.start-lead
        if connected and lead:
            overlap = round(item["overlap_ms"]*SR/1000*lead/pre)
            fade_in = min(lead, max(round(.006*SR), overlap))
            rows[-1] = replace(rows[-1], end=start+fade_in, fade_out=fade_in)
        else:
            fade_in = min(round(.008*SR), (note.end-start)//3)
        fade_out = min(round(.035*SR), (note.end-note.start)//3)
        rows.append(Unit(note, item, start, note.end, fade_in, fade_out))
        previous = note
    return tuple(rows)


def pitch_plan(units, samples, lead, *, flat=False, vibrato=True):
    """Rule-based preview, in cents relative to A4, at centers of 5 ms frames."""
    t = (np.arange((samples+lead+HOP-1)//HOP)+.5)*HOP - lead
    starts = np.array([u.note.start for u in units])
    cents = np.array([100.*(u.note.midi-69) for u in units])
    result = cents[np.maximum(0, np.searchsorted(starts, t, side="right")-1)]
    for i, unit in enumerate(units):
        note = unit.note
        if not i or units[i-1].note.end != note.start:
            result[(t >= unit.start) & (t < note.start)] = cents[i]
        elif not flat:
            width = min(.045*SR, (note.end-note.start)/4, (note.start-starts[i-1])/4)
            mask = np.abs(t-note.start) < width
            pos = .5 + .5*(t[mask]-note.start)/width
            result[mask] = cents[i-1] + (cents[i]-cents[i-1])*pos**2*(3-2*pos)
        if not flat and vibrato and note.end-note.start >= .45*SR:
            sec = (t-note.start)/SR
            taper = np.clip((sec-.25)/.2, 0, 1)*np.clip((note.end-t)/(.1*SR), 0, 1)
            result += 19*np.sin(2*np.pi*5.3*sec)*taper
    return result.astype(np.float32)
