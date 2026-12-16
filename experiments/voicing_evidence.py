"""Stratify pitch hits by two independent meters, level and the actual phone.

A vanishing pitch error on a true pause is not a success. Never expose
these scores, phone boundaries or measured pitch masks to a synthesizer.
"""
from collections import Counter

import numpy as np

from experiments import prepare_pitch
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.joint import sequence as seq


def stride(x):
    return np.lib.stride_tricks.sliding_window_view(x, prepare_pitch.WINDOW//HOP, axis=0)[
        ::prepare_pitch.STEP//HOP]


def regions(row, items, written=None):
    frames = row.frames
    n = len(row.f0)
    times = np.arange(n)*prepare_pitch.STEP+prepare_pitch.WINDOW//2
    k = np.maximum(0, np.searchsorted([m.start for m in items], times, side="right")-1)
    start = times-np.array([m.start for m in items])[k]
    stop = np.array([m.end for m in items])[k]-times
    inside = (start >= .080*SR) & (stop > .080*SR)
    voicing = stride(frames[:, ac.STRENGTH])
    levels = stride(frames[:, ac.LEVEL])
    if len(voicing) != n:
        raise ValueError("Different independent meter and frame clocks")
    stable = (voicing >= .8) & (levels > np.log(.008)/5)
    agree = np.abs(row.f0[:, 0]-row.f0[:, 1]) <= 35.
    neither = ~np.isfinite(row.f0).any(1)
    quiet = levels.max(1) < np.log(.008)/5
    i = np.searchsorted([p.stop for p in row.phones], times, side="right")
    symbol = np.asarray([seq.symbol(p.symbol) for p in row.phones])[i.clip(max=len(row.phones)-1)]
    breathe = symbol == seq.BREATH
    weak = ~stable.any(1)
    masks = dict(all=inside, stable=inside & stable.all(1), weak=inside & weak,
                 weak_agree=inside & weak & agree, weak_neither=inside & weak & neither,
                 weak_quiet=inside & weak & quiet, weak_breath=inside & weak & breathe,
                 silent=inside & quiet & neither, confirmed=inside & agree,
                 unvoiced=inside & neither, uncertain=inside & ~neither & ~agree)
    if written is not None:
        if written.state.shape != (len(frames),):
            raise ValueError("Expected a predicted state on the evaluation clock")
        predicted = written.state[times//HOP]
        vowel = (predicted >= seq.FIRST) & (predicted < seq.STOP)
        masks["weak_breath_as_vowel"] = inside & weak & breathe & vowel
    return masks


def compare(row, items, frames, written=None, errors=None):
    if frames.shape != row.frames.shape or not np.isfinite(frames).all():
        raise ValueError("Expected an aligned finite acoustic matrix")
    masks = regions(row, items, written)
    level = stride(frames[:, ac.LEVEL])
    voice = stride(frames[:, ac.STRENGTH]).mean(1)
    sounding = level.mean(1) > np.log(.008)/5
    periodic = (voice >= .5) & sounding
    if errors is not None and (errors.shape != sounding.shape or np.isinf(errors).any()):
        raise ValueError("Expected one pitch error in cents or NaN per meter window")
    result = {}
    for name, keep in masks.items():
        values = dict(total=int(keep.sum()), sounding=int((sounding & keep).sum()),
                      periodic=int((periodic & keep).sum()))
        if errors is not None:
            values.update(measured=int((keep & np.isfinite(errors)).sum()),
                          hit=int((keep & (np.abs(errors) <= 50.)).sum()),
                          octave=int((keep & (abs(abs(errors)-1200.) <= 50.)).sum()))
        result[name] = values
    return result


def combine(rows):
    if not rows:
        raise ValueError("Need measured songs")
    groups = set(rows[0])
    if any(set(r) != groups for r in rows):
        raise ValueError("Different evidence groups")
    out = {}
    for name in sorted(groups):
        total = Counter()
        for row in rows:
            total.update(row[name])
        out[name] = dict(total)
    return out
