"""Render fixed NIT scores and compare harmonic concentration on independent pitch grids."""

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import fft
import torch

from experiments import acoustic_diagnostics as diag, performance_data as songs, train_acoustic as train
from experiments.fit_attacks import attacks
from utvocal import analysis_v2 as ac, code_texture, performance as perf
from utvocal.dsp import HOP, SR
from utvocal.pretrain import nitech
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def windows(values):
    return np.lib.stride_tricks.sliding_window_view(values, 10)[::4]


def eligible(p):
    """Only the fixed recording determines eligibility. No output-dependent selection."""
    f = windows(p[:, ac.PITCH])
    hz = 440.*np.exp2(f.mean(1)/1200.)
    return ((windows(p[:, ac.STRENGTH]).min(1) > .9) & (np.ptp(f, axis=1) < 60)
            & (hz >= 120.) & (hz <= 1200.) & (windows(p[:, ac.LEVEL]).min(1) > np.log(.008)/5))


def concentration(x, pitch, keep, *, chunk=160):
    """50 ms windows, 20 ms steps. Estimate energy around the provided F0 only."""
    if x.shape != (len(pitch)*HOP,) or keep.shape != (len(windows(pitch)),) or chunk < 1:
        raise ValueError("Misaligned spectral comparison")
    spectra = np.lib.stride_tricks.sliding_window_view(x, 10*HOP)[::4*HOP]
    taper = np.hanning(10*HOP+1)[:-1].astype(np.float32)
    n = 4096
    bins = fft.rfftfreq(n, 1/SR)
    sel = (bins >= 6500.) & (bins < 16000.)
    f0 = 440.*np.exp2(windows(pitch).mean(1)/1200.)
    result = np.zeros(len(spectra))
    power = np.zeros_like(result)
    idx = np.flatnonzero(keep)
    for j in range(0, len(idx), chunk):
        rows = idx[j:j+chunk]
        hz = f0[rows, None]
        distance = abs(bins[sel]-hz*np.rint(bins[sel]/hz))
        near = distance <= np.maximum(.15*hz, 40.)
        mag = abs(fft.rfft(spectra[rows]*taper, n=n, norm="ortho")[:, sel])**2
        power[rows] = mag.sum(1)
        result[rows] = (mag*near).sum(1)/np.maximum(power[rows], 1.e-10)
    return result, power


def error(reference, rendered, cells):
    if not cells.any():
        raise ValueError("No eligible upper-band windows")
    a, b = reference[cells], rendered[cells]
    return dict(n=len(a), measured=float(a.mean()), synthesized=float(b.mean()),
                difference=float((b-a).mean()), error=float(abs(b-a).mean()))


def run(args):
    torch.set_num_threads(1)
    voice = perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner, args.device)
    if voice.proof["panel"] != sha256(args.data/"index.json") or voice.proof["splits"] != songs.split():
        raise ValueError("Mismatched acoustic panel")
    codec = V2Codec(args.checkpoint, args.device)
    upper = code_texture.Upper.load(codec, args.upper)
    flow = code_texture.load(codec, "flow8", args.flow)
    gallery = diag.Gallery(songs.read(args.data, "train"))
    audit = {s[-3:]:(fingerprint, x) for s, fingerprint, x, _ in nitech.load(args.raw/nitech.ARCHIVE)
             if s[-3:] in songs.split()[args.split]}
    records = {}
    for song in songs.read(args.data, args.split):
        source, wave = audit[song.key]
        if song.source != source or len(wave) != song.samples:
            raise ValueError("Mismatched original waveform")
        items = attacks(song).items
        plan, written = train.plan_song(items, len(song.frames), voice.timing, voice.tuner)
        row = train.Row(song.key, plan, written, song.frames)
        spans, nuclei = perf.segments(items, voice.timing.predict(items))
        prediction = perf.Prediction(None, plan, voice.predict(plan), spans, nuclei)
        keep = eligible(song.frames)
        ref, power = concentration(wave[:len(plan.pitch)*HOP], song.frames[:, ac.PITCH], keep)
        keep &= power > 1.e-8
        outputs = {}
        for name, kind in (("noise", "noise"), ("flow8", flow)):
            for extra in (False, True):
                arm = name+("/power" if extra else "")
                start = time.perf_counter()
                y = perf.synthesize(codec, prediction, kind=kind, upper=upper if extra else None)
                runtime = time.perf_counter()-start
                high, _ = concentration(y, plan.pitch, keep)
                harm = error(ref, high, keep)
                pitch = diag.pitch_outcomes(y, row, items, plan)
                recognized = ac.analyze(y, version=ac.REFINED)
                outputs[arm] = dict(vowels=diag.classify(song, recognized, gallery),
                                    targets=train.measure(row, recognized), pitch=pitch, high=harm,
                                    seconds=runtime, peak=float(abs(y).max()))
                print(song.key, arm, harm["n"], round(harm["error"], 4), pitch["stable"]["hit"], flush=True)
        records[song.key] = outputs
    metrics = diag.summary(records)
    for arm, fields in metrics.items():
        stats = [r[arm]["high"] for r in records.values()]
        fields["high"] = {k:float(np.mean([r[k] for r in stats])) if k != "n"
                          else sum(r[k] for r in stats) for k in stats[0]}
    proof = {k:sha256(v) for k, v in dict(score=args.data/"index.json", timing=args.timing,
             tuner=args.tuner, script=Path(__file__), perf=Path(perf.__file__),
             eval=Path(diag.__file__), texture=Path(code_texture.__file__)).items()}
    return dict(split=args.split, study=proof, credit=nitech.CREDIT, models=voice.models,
                codec=codec.checkpoint, upper=upper.fingerprint, flow=flow.fingerprint,
                device=args.device, summary=metrics, songs=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "raw", "frame", "temporal", "timing", "tuner", "checkpoint", "flow", "upper", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(d.resolve()) for d in (args.data, args.raw)):
        parser.error("Use a new output outside the source data")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for tag, r in result["summary"].items():
        print(tag, r["high"], r["pitch"]["stable"])
