"""Independent diagnostics for persistent score-key offsets in Kodoku.

The original score-only figures are never replaced. Estimate an integer shift
on the first quarter of notes only, test all systems on the remaining notes,
and check the raw WAV for odd harmonics inconsistent with a pure upper octave.
"""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import fft
import soundfile as sf

from experiments import kodoku_data as kd, kodoku_generalization as gen, prepare_pitch as prep, tune_pitch
from utvocal import score, tuning
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256


def regions(row):
    notes = gen.grid(row.events)
    t = np.arange(len(row.f0))*prep.STEP+prep.WINDOW//2
    j, inside = prep.coordinates(notes, t)
    valid = (abs(row.f0[:, 0]-row.f0[:, 1]) <= 35.) & inside
    t, j, pitch = t[valid], j[valid], row.f0[valid].mean(1)
    core = (t-notes[j, 0] >= .080*SR) & (notes[j, 1]-t >= .080*SR)
    return t, j, core, pitch, pitch-100*(notes[j, 2]-69)


def calibrate(count, j, core, delta):
    """One median per early note, no weighting by recording length."""
    cut = (count+3)//4
    use = (j < cut) & core
    centers = np.asarray([np.median(delta[use & (j == k)]) for k in np.unique(j[use])])
    if not len(centers):
        return dict(cut=cut, available=0, shift=0, center=None, support=0)
    center = float(np.median(centers))
    shift = int(round(center/100))
    count = int((abs(centers-shift*100) <= 60).sum())
    if len(centers) < 4 or count < .60*len(centers) or abs(shift) > 12 or abs(center-100*shift) > 35:
        shift = 0
    return dict(cut=cut, available=len(centers), shift=shift, center=center, support=count)


def evidence(audio, seconds, frequency, rate):
    """Odd and even lines of a candidate lower pitch vs their nearby detuned floors.

    A source exactly an octave higher only has even lines at the lower grid.
    Local side bins are controls for loud but diffuse energy in the same band.
    """
    if (audio.ndim != 1 or frequency.ndim != 1 or frequency.shape != seconds.shape
            or not len(frequency) or np.any(frequency < 50) or np.any(frequency > 900)):
        raise ValueError("Invalid raw harmonic check")
    half = round(rate*.040)
    centers = np.rint(rate*seconds).astype(int)
    if np.any(centers < half) or np.any(centers+half > len(audio)):
        raise ValueError("Raw harmonic check would leave the recording")
    nfft = 16384
    freq = frequency[:, None]
    lines = np.arange(1, 13)[None]*freq
    offsets = np.array([0., -.40, .40])[None, None]*freq[:, :, None]
    k = np.rint((lines[:, :, None]+offsets)*nfft/rate).astype(int)
    x = audio[centers[:, None]+np.arange(-half, half)]
    power = abs(fft.rfft(x*np.hanning(x.shape[1]), n=nfft))**2
    measured = power[np.arange(len(k))[:, None, None], k]
    def energy(m):
        x = measured[:, m::2].sum(1)
        return 10*np.log10((x[:, 0]+1.e-12)/(x[:, 1:].mean(1)+1.e-12)), x[:, 0]
    odd, a = energy(0)
    even, b = energy(1)
    ratio = a/(a+b+1.e-12)
    return dict(n=len(centers), odd_db=float(np.median(odd)), even_db=float(np.median(even)),
                odd_share=float(np.median(ratio)), clear=int(((odd > 6.) & (ratio > .01)).sum()))


def diagnose(row, tuner, archive, index):
    times, j, core, pitch, delta = regions(row)
    c = calibrate(len(row.events), j, core, delta)
    held = j >= c["cut"]
    if not (held & core).any():
        raise ValueError("No later note centers")
    bias = float(np.median(delta[held & core]))
    case = tune_pitch.song(row.key, gen.grid(row.events), row.f0, row.score_samples+HOP,
                           np.array([gen.category(e) for e in row.events]))
    if not np.array_equal(times, (case.rows+1)*HOP):
        raise ValueError("Mismatched detector clocks")
    curves = dict(flat=score.pitch_plan(case.units, case.samples, 0, flat=True), smooth=case.a,
                  rule=score.pitch_plan(case.units, case.samples, 0), learned=tuner.predict(case.units, case.samples, 0))
    metrics = {}
    for tag, curve in curves.items():
        err = case.measure(curve)[held]-pitch[held]
        for key, shift in (("original", 0), ("calibrated", c["shift"])):
            metrics[key+"_"+tag] = tune_pitch.metrics(err+100*shift)
    result = dict(key=row.key, singer=row.singer, early=c, test_center=bias, later=int(held.sum()),
                  systems=metrics)
    if abs(bias+1200) <= 100 or c["shift"] == -12:
        # A fixed center per later note. Never use amplitude or harmonic contrast to select it.
        take = held & core & (abs(delta+1200) <= 100)
        ids = [np.flatnonzero(take & (j == i)) for i in np.unique(j[take])]
        ids = [v[len(v)//2] for v in ids]
        if ids:
            raw = archive.read(index[row.key][".wav"])
            audio, sample_rate = sf.read(io.BytesIO(raw))
            result["odd"] = evidence(audio, times[ids]/SR, 440*np.exp2(pitch[ids]/1200.), sample_rate)
    return result


def run(a):
    if sha256(a.archive) != kd.SHA:
        raise ValueError("Need original Kodoku waveforms")
    tuner = tuning.Tuner.load(a.tuner)
    with zipfile.ZipFile(a.archive) as z:
        index = kd.source_files(z)
        rows = [diagnose(r, tuner, z, index) for r in kd.read(a.data)]
    def get(r, k):
        return r["systems"][k]["mean_abs"]
    pairs = [(f"{p}_learned", f"{p}_{tag}") for p in ("original", "calibrated")
             for tag in ("flat", "rule", "smooth")]+[("calibrated_learned", "original_learned")]
    comparisons = [gen.compare(rows, get, x, y) for x, y in pairs]
    return dict(credit=kd.CREDIT, inputs={k:sha256(f) for k, f in dict(data=a.data/"index.json",
                study=Path(__file__), archive=a.archive, tuner=a.tuner, source=Path(gen.__file__)).items()},
                shifts=Counter(r["early"]["shift"] for r in rows), test_frames=sum(r["later"] for r in rows),
                comparisons=comparisons, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tuner", "archive", "data", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()):
        parser.error("Use a fresh diagnostic report")
    result = run(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["shifts"], result["test_frames"])
    for comp in result["comparisons"]:
        print(comp["left"], comp["right"], comp["means"], comp["lower"], comp["interval"])
