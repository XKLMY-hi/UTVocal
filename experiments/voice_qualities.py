"""Numeric summaries of sustained vocal qualities. No files or classifier training."""

from dataclasses import dataclass

import numpy as np
from scipy import fft

from utvocal import analysis_v2 as ac, periodicity, resampling
from utvocal.dsp import HOP, SR


# A fixed 320 ms excerpt and three 80 ms inner windows. Selection is
# energy-based and never requires a pitched source or a technique label.
CLIP = 64*HOP
WINDOW = 16*HOP
FREQ = np.fft.rfftfreq(8192, 1./SR)
BASIC = ("periodicity", "voiced", "flatness_db", "brightness_db", "upper_db", "centroid_hz")
PITCHED = ("h1h2_db", "offgrid_db")


@dataclass(frozen=True)
class Measurement:
    values: dict[str, float]
    pitch: float | None
    envelope: np.ndarray | None


def excerpt(audio, rate):
    if (audio.ndim != 1 or len(audio) < round(.32*rate) or not np.isfinite(audio).all()
            or np.max(abs(audio)) < 1.e-6):
        raise ValueError("Expected at least 320 ms of finite, non-silent mono audio")
    # Select the energy midpoint in original sample space. Only resample
    # around the requested region but allow the FIR to see its neighbors.
    n = int(np.ceil(.32*rate))
    energy = np.cumsum(audio.astype(float)**2)
    center = np.searchsorted(energy, .5*energy[-1])
    idx = int(np.clip(center-n//2, 0, len(audio)-n))
    start, end = max(0, idx-400), min(len(audio), idx+n+400)
    x = resampling.to_48k(audio[start:end], rate)
    pos = round((idx-start)*SR/rate)
    y = x[pos:pos+CLIP]
    peak = float(abs(y).max())
    if y.shape != (CLIP,) or peak < 1.e-6:
        raise ValueError("Invalid central excerpt")
    return np.asarray(y*(.5/peak), np.float32)


def analyze(x):
    if x.shape != (CLIP,) or not np.isfinite(x).all() or not abs(x).max() > 0.:
        raise ValueError("Expected a complete 48 kHz excerpt")
    middle = CLIP//2
    k = middle-24*HOP-(ac.WINDOW-HOP)//2+np.arange(48)*HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, ac.WINDOW)[k]
    controls = ac.analyze_frames(frames, "auto", version=ac.REFINED)
    _, confidence = periodicity.periodic(frames)
    inner = x[middle-24*HOP:middle+24*HOP].reshape(3, WINDOW).astype(float)
    wave = inner*np.hanning(WINDOW)
    power = np.abs(fft.rfft(wave, n=8192))**2
    region = (FREQ >= 150) & (FREQ < 6500)

    def db(mask):
        if mask.ndim == 1:
            mask = mask[None]
        return 10*np.log10((mask*power).sum(1)+1.e-14)

    body = power[:, region]
    centroid = (body@FREQ[region])/np.maximum(body.sum(1), 1.e-14)
    normalized = body/np.maximum(body.mean(1, keepdims=True), 1.e-14)
    flatness = 10*np.mean(np.log10(np.maximum(normalized, 1.e-10)), axis=1)
    voiced = ((controls[:, ac.STRENGTH] >= .85)
              & (controls[:, ac.LEVEL] >= np.log(.004)/5))
    values = dict(periodicity=float(np.median(confidence)), voiced=float(voiced.mean()),
                  flatness_db=float(np.median(flatness)),
                  brightness_db=float(np.median(db((FREQ >= 2300) & (FREQ < 5000))
                                                -db((FREQ >= 120) & (FREQ < 1200)))),
                  upper_db=float(np.median(db((FREQ >= 6800) & (FREQ < 16000))-db(FREQ < 6000))),
                  centroid_hz=float(np.median(centroid)))
    p = controls[:, ac.PITCH]
    valid = voiced.reshape(3, 16).all(1) & (np.ptp(p.reshape(3, 16), axis=1) <= 100.)
    # At least two individually stable windows, with consistent central pitch.
    notes = np.median(p.reshape(3, 16), axis=1)
    if valid.sum() < 2 or np.ptp(notes[valid]) > 100.:
        return Measurement(values, None, None)
    hz = 440.*np.exp2(notes[:, None]/1200.)
    phase = (2*np.pi/SR)*hz*np.arange(WINDOW)[None]
    h1, h2 = [abs((wave*np.exp(1j*phase*i)).sum(1)) for i in (1, 2)]
    band = (FREQ > 800) & (FREQ < 5800)
    far = abs(FREQ-np.round(FREQ/hz)*hz) > np.maximum(40., .15*hz)
    values.update(h1h2_db=float(np.median(20*np.log10((h1[valid]+1.e-9)/(h2[valid]+1.e-9)))),
                  offgrid_db=float(np.median((db(far & band)-db(band))[valid])))
    env = controls[np.repeat(valid, 16), ac.ENV].mean(0, dtype=float)
    return Measurement(values, float(np.median(notes[valid])), env-env.mean())


def summary(measurements):
    entries = list(measurements)
    if not entries:
        raise ValueError("No observations")
    pitched = [r for r in entries if r.pitch is not None]
    medians = {k:float(np.median([r.values[k] for r in entries])) for k in BASIC}
    if pitched:
        medians.update({k:float(np.median([r.values[k] for r in pitched])) for k in PITCHED})
    return dict(n=len(entries), stable=len(pitched), median=medians)


def contrast(pairs, *, max_cents=50):
    """Report direct paired changes, separating cardinality of each comparison."""
    result = {}
    all_entries, voice, match = [], [], []
    for speaker, base, target in pairs:
        all_entries.append((speaker, base, target))
        if base.pitch is not None and target.pitch is not None:
            voice.append((speaker, base, target))
            if abs(target.pitch-base.pitch) <= max_cents:
                match.append((speaker, base, target))
    for name, entries in (("all", all_entries), ("stable", voice), ("matched", match)):
        people = sorted({r[0] for r in entries})
        row = dict(n=len(entries), performers=len(people), effects={})
        result[name] = row
        if not entries:
            continue
        metrics = list(BASIC)
        if name != "all":
            metrics += [*PITCHED, "cents"]
        for k in metrics:
            values = np.array([b.pitch-a.pitch if k == "cents" else b.values[k]-a.values[k]
                               for _, a, b in entries])
            persons = np.array([np.median([y for (j, _, _), y in zip(entries, values) if j == s])
                                for s in people])
            row["effects"][k] = dict(median=float(np.median(values)), positive=int((values > 0).sum()),
                                     performer_median=float(np.median(persons)),
                                     positive_performers=int((persons > 0).sum()))
    return result
