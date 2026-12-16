"""Counterfactual octave sampling without a pitch transformation of the voice.

Measure harmonic amplitudes just once on the low note. Keeping only H2, H4,
H6, ... of that very same measurement changes the observable grid but cannot
change the recorded person, vowel, time, channel or phonation. No waveforms
are synthesized by this experiment.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import fft

from experiments import singer_data as ds
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.joint import tract as tr
from utvocal.pretrain import corpus, features
from utvocal.provenance import sha256


FORMAT = "utvocal.partial_omission.v1"
COUNT = 96
PARTIALS = np.arange(1, COUNT+1)
ODD = np.arange(0, COUNT, 2)
EVEN = np.arange(1, COUNT, 2)


def samples(pcm, first, count):
    """Centers and zero padding must agree exactly with the V2.1 analysis."""
    start = (first*HOP+HOP//2)-ac.WINDOW//2
    end = start+(count-1)*HOP+ac.WINDOW
    if first < 0 or count <= 0 or (first+count)*HOP > len(pcm) or pcm.ndim != 1:
        raise ValueError("Range outside the recording")
    x = pcm[max(start, 0):min(end, len(pcm))]
    x = np.pad(x, (max(0, -start), max(0, end-len(pcm))))
    return np.lib.stride_tricks.sliding_window_view(x, ac.WINDOW)[::HOP]


def partials(frames, hz):
    if (frames.shape != (len(hz), ac.WINDOW) or not np.isfinite(frames).all()
            or not np.isfinite(hz).all() or (hz < tr.FREQ[-1]/(COUNT-2)).any() or (hz > 1300.).any()):
        raise ValueError("Unsupported measurement grid")
    window = np.hanning(ac.WINDOW+1)[:-1].astype(np.float32)
    spectrum = np.abs(fft.rfft(frames*window, n=ac.NFFT))
    x = ac.at(spectrum, hz[:, None]*(PARTIALS*ac.NFFT/SR))
    return np.log(np.maximum(x, 1.e-6))/5.


def envelope(log_amp, hz):
    if (log_amp.ndim != 2 or hz.shape != (len(log_amp),) or not np.isfinite(log_amp).all()
            or not np.isfinite(hz).all() or np.any(hz <= 0.) or np.any(hz*log_amp.shape[1] < tr.FREQ[-1])):
        raise ValueError("Missing harmonics")
    x = ac.at(log_amp, tr.FREQ[None]/hz[:, None]-1.)
    return tr.zero_gain(np.maximum(x-x.max(1, keepdims=True), -ac.LOG_SPAN/5))


def observe(wav, controls):
    """Store only the measured envelopes and low-order relative harmonics."""
    hz = 440.*np.exp2(controls[:, ac.PITCH].astype(float)/1200.)
    lines = partials(wav, hz)
    low = envelope(lines, hz)
    even = envelope(lines[:, EVEN], 2*hz)
    # Control that retains only odd lines. Interpolate on the lower grid.
    odd = envelope(ac.at(lines[:, ODD], np.broadcast_to((PARTIALS[None]-1.)/2., lines.shape)), hz)
    # Isolate loss of the fundamental vs all other odd lines.
    first = lines.copy()
    first[:, 0] = first[:, 1]
    other = lines.copy()
    other[:, 2:-1:2] = .5*(lines[:, 1:-2:2]+lines[:, 3::2])
    without_first = envelope(first, hz)
    with_first = envelope(other, hz)
    # Use only H2-H12 and H1, H3, ..., H11 targets downstream. This subset
    # is below Nyquist for every actual observation.
    h = lines[:, :12].copy()
    h -= h[:, 1::2].mean(1, keepdims=True)
    return dict(full=low, even=even, odd=odd, no1=without_first, keep1=with_first, lines=h)


def source(args, folder):
    panel = ds.read(folder)
    if (panel["manifest"] != sha256(args.data/"corpus.json")
            or panel["analysis"] != sha256(args.features/"features.json")
            or panel["script"] != sha256(Path(ds.__file__))):
        raise ValueError("Use matching stable windows")
    return panel


def proof(args):
    return dict(data=sha256(args.data/"corpus.json"), controls=sha256(args.features/"features.json"),
                script=sha256(Path(__file__)), panels=[sha256(f) for f in args.panels],
                code={m.__name__:sha256(Path(m.__file__)) for m in (ds, tr, ac, features, corpus)})


def extract(args):
    start = time.perf_counter()
    expected = proof(args)
    panels = [source(args, p) for p in args.panels]
    if [p["partitions"] for p in panels] != [["train", "valid"], ["test"]]:
        raise ValueError("Need disjoint development and held panels in that order")
    rows = defaultdict(list)
    for p in panels:
        for m in p["rows"]:
            track = p["tracks"][m["track"]]
            if track["style"] in ds.ORDINARY:
                rows[track["source"]].append((track, m))
    print(len(rows), "files. Checking full caches", flush=True)
    meta, pcm, controls = features.load(args.data, args.features, full=True, version=ac.REFINED)
    out, records = defaultdict(list), []
    counts = Counter()
    for row in meta["items"]:
        key = row["source_sha256"]
        if key not in rows:
            continue
        spans = rows.pop(key)
        region = slice(row["start"], row["start"]+row["blocks"])
        x = pcm[region].reshape(-1)
        frames = controls[region].reshape(-1, ac.CHANNELS)
        chunk = []
        for track, trial in spans:
            idx = trial["start"]
            y = frames[idx:idx+ds.WINDOW]
            if (track["singer"] not in ds.allowed(row["split"]) or row["split"] != track["split"]
                    or row["family"] != "vocalset/"+track["singer"] or row["task"] != track["task"]
                    or row["style"] != track["style"] or row["vowel"] != track["vowel"]
                    or row["rail_fraction"] > .001 or len(frames) != track["frames"]
                    or not np.allclose(ds.summary(y), trial["value"], atol=1.e-6)
                    or abs(69.+np.median(y[:, ac.PITCH])/100.-trial["midi"]) > 1.e-4):
                raise ValueError("Mismatched public recording, selection or stable window")
            records.append(dict(source=key, singer=track["singer"], split=row["split"], task=row["task"],
                                vowel=row["vowel"], start=idx, note=trial["midi"], group=trial["anchor"]))
            chunk.append((samples(x, idx, ds.WINDOW), y))
            counts[row["split"]] += 1
        audio, values = (np.concatenate(v) for v in zip(*chunk, strict=True))
        observations = observe(audio, values)
        observations["current"] = tr.zero_gain(values[:, ac.ENV])
        observations["confidence"] = values[:, ac.STRENGTH, None]
        for name, value in observations.items():
            out[name].append(value.reshape(len(spans), ds.WINDOW, -1).mean(1).astype("<f4"))
        if len(records)//1000 > (len(records)-len(spans))//1000:
            print(len(records), round(time.perf_counter()-start, 1), flush=True)
    if rows or proof(args) != expected:
        raise ValueError("Missing measurement or changed source")
    result = dict(format=FORMAT, proof=expected, credits=meta["credits"]["vocalset"], counts=counts,
                  changes="Paired 80 ms harmonic envelopes and missing-partial diagnostics",
                  seconds=time.perf_counter()-start, rows=records)
    with args.out.open("xb") as f:
        np.savez(f, **{k:np.concatenate(x) for k, x in out.items()},
                 info=json.dumps(result, ensure_ascii=False, allow_nan=False))
    return result


def read(path, split):
    names = ("current", "full", "even", "odd", "keep1", "no1", "confidence", "lines")
    with np.load(path, allow_pickle=False) as d:
        info = json.loads(d["info"].item())
        if info["format"] != FORMAT or info["proof"]["script"] != sha256(Path(__file__)):
            raise ValueError("Wrong octave measurement version")
        n = len(info["rows"])
        ids = [i for i, r in enumerate(info["rows"]) if r["split"] == split]
        rows = [info["rows"][i] for i in ids]
        if (len(rows) != info["counts"][split] or {r["singer"] for r in rows} != set(ds.allowed(split))
                or len({(r["source"], r["group"]) for r in rows}) != len(rows)):
            raise ValueError("Wrong panel coverage or partition")
        data = {}
        for name in names:
            array = d[name]
            if array.shape != (n, {"confidence":1, "lines":12}.get(name, tr.N)):
                raise ValueError("Unexpected data channel")
            data[name] = array[ids].astype(float)
            if not np.isfinite(data[name]).all():
                raise ValueError("Invalid measurements")
    return rows, data, info["proof"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--panels", nargs=2, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.data, args.features)):
        p.error("Use a new measurement file outside the inputs")
    result = extract(args)
    print(result["counts"], round(result["seconds"], 1))
