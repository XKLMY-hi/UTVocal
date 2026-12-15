"""Diagnostic replication of the short/down-octave and vowel-separation failures."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import stft
import torch

from experiments.check_pitch import track
from experiments.compare_numeric import index_cases
from experiments.numeric_audit import REST, classify, observe
from utvocal.dsp import SR
from utvocal.inference import LocalCodec, load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.score import Note, Score
from utvocal.voicebank import resolve_entry


def difference_pitch(audio):
    """Fixed-support, cumulative mean normalized differences, no target prior."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, 2400)[::480].astype(float)
    x = frames - frames.mean(1, keepdims=True)
    # Sum (x[t] - x[t+lag])^2 for a fixed 1799 samples and lags 1..601.
    width = 1799
    lag = np.arange(1, 602)
    energy = np.pad(np.cumsum(x*x, axis=1), ((0, 0), (1, 0)))
    fft = np.fft.rfft(x, n=4096)
    ref = np.fft.rfft(x[:, :width], n=4096)
    corr = np.fft.irfft(fft*ref.conj())[:, lag]
    diff = energy[:, width:width+1] + energy[:, width+lag] - energy[:, lag] - 2*corr
    cmnd = diff * lag / np.maximum(np.cumsum(diff, axis=1), 1e-12)
    middle = cmnd[:, 39:600]
    minima = (middle <= cmnd[:, 38:599]) & (middle < cmnd[:, 40:601])
    candidates = minima & (middle < .15)
    idx = np.where(candidates.any(1), candidates.argmax(1), middle.argmin(1)) + 39
    a, b, c = [cmnd[np.arange(len(idx)), idx+k] for k in (-1, 0, 1)]
    dx = (.5*(a-c)/np.maximum(a-2*b+c, 1e-12)).clip(-.5, .5)
    valid = (b < .35) & (energy[:, -1] > 2400*.004**2)
    return np.where(valid, SR/(idx+1+dx), np.nan)


def spectrum(audio, width):
    """Independent implementation of the broad-band descriptor with adjustable width."""
    freq, _, z = stft(audio, SR, nperseg=2400, noverlap=1920, boundary=None, padded=False)
    power = abs(z)**2
    bands = np.stack([np.exp(-.5*((freq-c)/width)**2) @ power for c in range(200, 4001, 200)])
    db = 10*np.log10(bands/np.maximum(bands.sum(0), 1e-12)+1e-6)
    margin = db.shape[1]//4
    return np.median(db[:, margin:db.shape[1]-margin], axis=1)


def diagnose(args, baseline):
    original = index_cases(baseline)
    profile = baseline["protocol"]
    if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
        raise ValueError("Wrong model")
    codec = LocalCodec(args.base, baseline["device"], pitch_head=args.head)
    plain = LocalCodec(args.base, baseline["device"])
    renderer = PhraseRenderer(args.bank, codec)
    sources = {r["alias"]:r for r in baseline["sources"]}
    counts = dict(frames=0, primary_hits=0, alternative_hits=0, missed_primary=0,
                  recovered=0, still_missing=0, outside_tolerance=0)
    hits = {width:{} for width in [120, 180, 260]}
    for suffix, midi in profile["layers_midi"].items():
        for width in hits:
            hits[width][suffix] = {}
        hz = 440*2**((midi-69-12)/12)
        for syllable in profile["vowels"] + profile["consonant_vowels"]:
            alias = f"- {syllable}{suffix}"
            info = sources[alias]
            entry = resolve_entry(renderer.report, alias)
            path = args.bank/entry["wav"]
            if sha256(path) != info["file_sha256"]:
                raise ValueError(f"Source changed: {alias}")
            pre = info["pre"]
            raw = load_audio(path, start=info["start"], stop=info["stop"])
            packet = codec.encode(raw)
            signals = dict(raw=raw[pre:], base=plain.decode(packet)[pre:],
                           locked=codec.decode(packet)[pre:])
            for ratio, shifts in [(.25, [-1200]), (1, [0, 1200])]:
                count = round(info["native"]*ratio)
                note = Note("?"+alias, midi, pre+REST, pre+REST+count)
                phrase = renderer.prepare(Score((note,), note.end+REST), flat=True)
                for shift in shifts:
                    stat, signal = observe(renderer, phrase, count, midi, shift)
                    if stat["within_50"]/stat["frames"] != original[alias, shift, ratio]:
                        raise RuntimeError("Could not replicate baseline")
                    if ratio == 1:
                        signals[str(shift)] = signal
                        continue
                    first = track(signal, max_hz=1200)
                    second = difference_pitch(signal)
                    miss = ~np.isfinite(first)
                    ok = abs(1200*np.log2(second/hz)) <= 50
                    counts["frames"] += len(first)
                    counts["primary_hits"] += stat["within_50"]
                    counts["alternative_hits"] += int(ok.sum())
                    counts["missed_primary"] += int(miss.sum())
                    counts["recovered"] += int((miss & ok).sum())
                    counts["still_missing"] += int((miss & ~np.isfinite(second)).sum())
                    counts["outside_tolerance"] += int((miss & np.isfinite(second) & ~ok).sum())
            for width, group in hits.items():
                for name, x in signals.items():
                    group[suffix].setdefault(name, []).append(spectrum(x, width))
    n = len(profile["vowels"])
    retrieval = {}
    for width, group in hits.items():
        tally = {}
        for layer in group.values():
            for name, matrix in layer.items():
                pred = classify(matrix[:n], matrix[n:])
                tally[name] = tally.get(name, 0) + int((pred == np.arange(n)).sum())
        retrieval[width] = tally
    for name, condition in [("raw", "input"), ("0", "0"), ("1200", "1200")]:
        if retrieval[180][name] != sum(r["correct"] for r in baseline["retrieval"]
                                       if r["condition"] == condition):
            raise RuntimeError("Could not replicate vowel template counts")
    return dict(pitch=counts, retrieval=retrieval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = diagnose(args, json.loads(args.report.read_text(encoding="utf8")))
    print(json.dumps(result, indent=2))
