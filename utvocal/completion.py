"""Explicit fallback for missing Japanese CV combinations with known landmarks.

Only authored aliases on one layer are candidates. Do not turn unlabelled
material into speech or reinterpret a literal or ambiguous user choice.
"""

from collections import defaultdict

import numpy as np

from .dsp import SR
from .japanese import ROMAJI, phones
from .score import VOWELS, hiragana, note_name, select
from .voicebank import MissingAlias


VERSION = "cv-splice-1"
FADE = round(.020*SR)
MIN_TAIL = round(.080*SR)
# Deterministic preferences, never substitute a different initial.
ORDER = dict(a="oeui", i="euao", u="oiae", e="iaou", o="uaei")


def interval(entry):
    return entry["wav"], entry["start_sample"], entry["end_sample"]


def _position(ms):
    return round(ms*SR/1000)


def _inventory(report, prefix, suffix):
    aliases = defaultdict(list)
    initials, nuclei = defaultdict(set), defaultdict(set)
    for r in report["entries"]:
        name = r["alias"]
        if (r["source"] == "filename" or "completion" in r or not name.startswith(prefix)
                or not name.endswith(suffix)):
            continue
        part = name.removeprefix(prefix).removesuffix(suffix)
        context, sep, symbol = part.partition(" ")
        if not sep:
            context, symbol = "", part
        elif context not in ("a", "i", "u", "e", "o", "n", "-"):
            continue
        if symbol not in ROMAJI:
            continue
        initial, vowel = phones(symbol)
        key = interval(r)
        initials[key].add(initial)
        nuclei[key].add(vowel)
        aliases[part].append((context, initial, vowel, r))

    donors = []
    for candidates in aliases.values():
        if len(candidates) != 1:
            continue
        context, initial, vowel, r = candidates[0]
        if vowel == "N":
            continue
        key = interval(r)
        rate = report["audio"][r["wav"]]["sample_rate"]
        length = round((key[2]-key[1])*SR/rate)
        point = _position(r["preutterance_ms"])
        fixed = _position(r["consonant_ms"])
        if not 0 <= point < length or not 0 <= fixed <= length:
            continue
        # A single sound mapped to unrelated syllables is no evidence
        # that it contains a specific attack or vowel.
        # Loose non-periodic indexing only marks onset plus up to 15 ms
        # of lead silence. Require a later, user-supplied vowel landmark.
        minimum = 20 if r["source"] == "loose" and report.get("material") else 10
        attack = (len(initials[key]) == 1 and bool(initial) and point >= _position(minimum)
                  and point+FADE <= length and _position(r["overlap_ms"]) <= point)
        start = max(fixed, point+_position(25)) if initial else point
        body = len(nuclei[key]) == 1 and start+MIN_TAIL <= length
        if attack or body:
            donors.append((context, initial, vowel, r, point if attack else None, start if body else None))
    return donors


class Completer:
    """One resolver per layout. Never add virtual entries to the inventory."""

    def __init__(self):
        self.layers = {}

    def __call__(self, report, note, previous):
        try:
            return select(report, note, previous)
        except MissingAlias:
            kana = hiragana(note.lyric)
            if kana not in ROMAJI or not phones(kana)[0]:
                raise
        onset, target = phones(kana)
        last = "-"
        if previous and previous.end == note.start:
            last = VOWELS.get(hiragana(previous.lyric[-1]), "-")
        contexts = tuple(dict.fromkeys((last, "", "-")))
        layer = report["prefix_map"].get(note_name(note.midi), {})
        affixes = layer.get("prefix", ""), layer.get("suffix", "")
        source = id(report), affixes
        if source not in self.layers:
            self.layers[source] = _inventory(report, *affixes)
        attacks, bodies = [], []
        for ctx, initial, vowel, r, pre, start in self.layers[source]:
            if ctx not in contexts:
                continue
            if pre is not None and initial == onset and vowel != target:
                rank = contexts.index(ctx), ORDER[target].index(vowel), r["alias"]
                attacks.append((rank, r, pre))
            if start is not None and vowel == target and initial != onset:
                rank = bool(initial), ctx not in ("-", ""), ctx != "-", r["alias"]
                bodies.append((rank, r, start))
        for _, attack, pre in sorted(attacks):
            for _, body, start in sorted(bodies):
                if attack["wav"] == body["wav"]:
                    continue
                return dict(alias=kana, source="completion", preutterance_ms=attack["preutterance_ms"],
                            consonant_ms=attack["preutterance_ms"]+1000*FADE/SR,
                            overlap_ms=attack["overlap_ms"], completion=(attack, body),
                            splice=(VERSION, pre, start, FADE))
        raise MissingAlias(f"No independent same-layer attack and vowel for {kana!r} at {note.start/SR:.3f}s")


def splice(item, attack, body):
    """Join on the 48 kHz input clock, before neural analysis. No F0 assumption."""
    version, pre, start, fade = item["splice"]
    x, y = np.asarray(attack, dtype=np.float32), np.asarray(body, dtype=np.float32)
    if (version != VERSION or fade != FADE or x.ndim != 1 or y.ndim != 1
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or pre < _position(10) or pre+fade > len(x) or start < 0 or start+MIN_TAIL > len(y)):
        raise ValueError("Invalid attack or vowel interval")
    if np.array_equal(x, y):
        raise ValueError("Identical audio cannot supply independent attack and vowel")
    u, v = x[pre:pre+fade].astype(float), y[start:start+fade].astype(float)
    # Normalize only the overlap and only for correlated sources. Independent
    # sources use equal power. No polarity inversion or persistent gain edit.
    rho = np.clip(u@v/max(1.e-12, np.linalg.norm(u)*np.linalg.norm(v)), -.5, 1.)
    t = np.linspace(0., np.pi/2, fade)
    left, right = np.cos(t), np.sin(t)
    mixed = (left*u+right*v)/np.sqrt(1+2*rho*left*right)
    return np.concatenate((x[:pre], mixed.astype(np.float32), y[start+fade:]))


def describe(units):
    """Disclose both real donors in the order heard."""
    for i, unit in enumerate(units):
        if "completion" in unit.entry:
            x, y = unit.entry["completion"]
            yield f"Note {i+1} {unit.note.lyric!r} uses attack {x['alias']!r} and vowel {y['alias']!r}"
