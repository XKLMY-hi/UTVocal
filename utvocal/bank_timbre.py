"""Compact measured vowel references for the score-only acoustic path.

This module never fits a network. Keep the measured profiles local to the bank.
A missing or unvoiced reference is reported instead of inventing a vocal F0.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import analysis_v2 as ac, resampling
from .dsp import HOP, SR
from .inference import load_audio
from .provenance import sha256
from .timbre import centered
from .voicebank import resolve_entry, MissingAlias
from .vowel_prior import VOWELS


KANA = "あいうえお"
WINDOW = 16


@dataclass(frozen=True)
class Reference:
    vowel: str
    midi: float
    envelope: np.ndarray
    source: str
    start: int
    frames: int
    strength: float
    pitch_range_cents: float

    def __post_init__(self):
        if (self.vowel not in tuple(VOWELS) or not 0 <= self.midi <= 127
                or not 0 <= self.strength <= 1 or not 0 <= self.pitch_range_cents <= 100
                or self.start < 0 or self.frames < WINDOW or not self.source
                or self.envelope.shape != (len(ac.KNOTS),) or not np.isfinite(self.envelope).all()):
            raise ValueError("Invalid measured vowel reference")


def stable(frames, pre):
    """Find 80 ms of stable phonation after the UTAU vowel landmark.

    Rank eligible windows by spectral steadiness and pitch stability, breaking
    ties in favor of stronger periodicity and earlier windows. Every clip has
    one vote regardless of its length, level or number of overlapping windows.
    """
    if (frames.ndim != 2 or frames.shape[1] != ac.CHANNELS or not np.isfinite(frames).all()
            or pre < 0 or not np.isfinite(pre)):
        raise ValueError("Invalid control measurements or anchor")
    if len(frames) < WINDOW:
        return None
    k = np.arange(len(frames)-WINDOW+1)
    mid = (k+WINDOW/2)*HOP
    energy = frames[:, ac.LEVEL]
    selected = np.lib.stride_tricks.sliding_window_view(frames, WINDOW, axis=0)
    score = selected[:, ac.STRENGTH]
    level = selected[:, ac.LEVEL]
    delta = np.ptp(selected[:, ac.PITCH], axis=1)
    keep = ((mid >= pre+.060*SR) & (score.min(1) >= .85) & (delta <= 100.)
            & (level.min(1) >= max(np.log(.004)/5, float(energy.max())-np.log(10.)/5)))
    if not keep.any():
        return None
    choices = k[keep]
    env = selected[keep, ac.ENV].transpose(0, 2, 1)
    drift = centered(env).std(1).mean(1)*100/np.log(10)
    cost = drift+delta[keep]/100+(1-score[keep].mean(1))
    return int(choices[np.argmin(cost)])


def measure(audio, pre, vowel, source):
    """The anchor and the input audio share a 48 kHz clock."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or vowel not in tuple(VOWELS):
        raise ValueError("Expected mono audio and a labeled vowel")
    n = len(x)//HOP
    padded = np.pad(x, (0, -len(x) % (4*HOP)))
    p = ac.analyze(padded, version=ac.REFINED)[:n]
    i = stable(p, pre)
    if i is None:
        return None
    z = p[i:i+WINDOW]
    return Reference(vowel, 69.+float(np.median(z[:, ac.PITCH]))/100,
                     z[:, ac.ENV].mean(0, dtype=float), source, i, WINDOW,
                     float(z[:, ac.STRENGTH].mean()), float(np.ptp(z[:, ac.PITCH])))


def read_entry(bank: Path, entry, vowel):
    path = (bank/entry["wav"]).resolve()
    if not path.is_relative_to(bank.resolve()):
        raise ValueError("Reference audio must be inside the voicebank")
    signal = load_audio(path, start=entry["start_sample"], stop=entry["end_sample"],
                        resampler=resampling.VERSION)
    return measure(signal, max(0., entry["preutterance_ms"]*SR/1000), vowel, sha256(path))


def collect(bank, report, *, note=None, suffix="", vowels=VOWELS):
    """Use only isolated VCV or CV vowels in a requested layer. Do not scan query WAVs."""
    if not vowels or len(set(vowels)) != len(vowels) or not set(vowels).issubset(VOWELS):
        raise ValueError("Specify each requested reference vowel once")
    if report.get("material") or (note and suffix):
        raise ValueError("Use one pitched layer by exact suffix or by prefix mapping")
    found, skipped = [], {}
    for vowel in vowels:
        token = KANA[VOWELS.index(vowel)]
        for alias in ("- "+token, token):
            try:
                entry = resolve_entry(report, alias+suffix, note)
            except MissingAlias:
                continue
            ref = read_entry(bank, entry, vowel)
            if ref is None:
                skipped[vowel] = "no_stable_vowel"
            elif ref.source in {x.source for x in found}:
                skipped[vowel] = "shared_recording"
            else:
                found.append(ref)
            break
        else:
            skipped[vowel] = "missing"
    return tuple(found), skipped
