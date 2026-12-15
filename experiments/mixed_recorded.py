"""Stress the same held-out VCV bank with and without simulated recording noise.

Target note and note boundaries come from the frozen protocol. All windows after
the nominal attack are retained. No automatic exclusion based on output pitch.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import sosfiltfilt
import torch

from experiments.check_pitch import track
from experiments.mixed_support import LP, render
from experiments.numeric_audit import PROFILE, descriptor, pitch_stats
from utvocal.dsp import SR
from utvocal.inference import load_audio
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.voicebank import resolve_entry, scan


def meter(x, pre, target, ref):
    y = x[pre:]
    out = dict(peak=float(abs(x).max()), envelope_db=float(abs(descriptor(y)-ref).mean()))
    for k, z in (("low",sosfiltfilt(LP, x)[pre:]), ("full",y)):
        m = pitch_stats(track(z, max_hz=1200), target)
        out[k] = {field:m[field] for field in ("frames","detected","within_50","octave_errors")}
    return out


def snr(x, y):
    return float(20*np.log10(max(1e-9,np.linalg.norm(x))/max(1e-9,np.linalg.norm(x-y))))


def evaluate(codec, folder, sources, *, refined=False):
    inventory = scan(folder)
    profile = json.loads(PROFILE.read_text(encoding="utf8"))
    panel = {f"- {a}{k}":v for k,v in profile["layers_midi"].items()
             for a in profile["vowels"]+profile["consonant_vowels"]}
    if len(sources) != len(panel) or set(panel) != {item["alias"] for item in sources}:
        raise ValueError("Unexpected diagnostic panel")
    rows = []
    for j, item in enumerate(sources):
        alias = item["alias"]
        entry = resolve_entry(inventory, alias)
        path = folder/entry["wav"]
        if (sha256(path) != item["file_sha256"] or entry["start_sample"] != item["start"] or
                entry["end_sample"] != item["stop"] or round(entry["preutterance_ms"]*SR/1000) != item["pre"]):
            raise ValueError("Frozen alias/timing mismatch")
        pre = item["pre"]
        clean = load_audio(path, start=item["start"], stop=item["stop"], resampler=codec.resampler)
        if len(clean)-pre != item["native"]:
            raise ValueError("Unexpected source length")
        ref = descriptor(clean[pre:])
        noise = np.random.default_rng(j+163).normal(size=len(clean))
        noise *= np.linalg.norm(clean[pre:])/np.linalg.norm(noise[pre:])
        for condition in ("native","clean","15","6","3"):
            target = 440*2**((panel[alias]-69+4)/12)
            source = clean
            if condition.isdecimal():
                source = (clean+noise*10**(-int(condition)/20)).astype("float32")
            if condition == "native":
                waves = render(codec, source, target_hz=None, refined=refined)
                record = {k:dict(snr=snr(clean,y), early_snr=snr(clean[:pre],y[:pre]),
                                 envelope_db=float(abs(descriptor(y[pre:])-ref).mean()))
                          for k,y in waves.items()}
            else:
                waves = render(codec, source, target_hz=target, refined=refined)
                record = {k:meter(y, pre, target, ref) for k,y in waves.items()}
            rows.append(dict(alias=alias, condition=condition, systems=record))
        if (j+1)%10 == 0:
            print(j+1, "/", len(sources), flush=True)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"]].append(r["systems"])
    result = {}
    for tag, group in groups.items():
        arms = {}
        for name in group[0]:
            terms = [r[name] for r in group]
            out = dict(count=len(terms), median_db=float(np.median([t["envelope_db"] for t in terms])))
            if tag == "native":
                for k in ("snr","early_snr"):
                    out[k] = float(np.median([t[k] for t in terms]))
                    out[k+"_paired_delta"] = float(np.median([r[name][k]-r["plain"][k] for r in group]))
            else:
                out["peak"] = max(t["peak"] for t in terms)
                for band in ("low","full"):
                    stats = {k:sum(t[band][k] for t in terms) for k in terms[0][band]}
                    delta = [r[name][band]["within_50"]-r["plain"][band]["within_50"] for r in group]
                    out[band] = dict(**stats, gained=sum(d>0 for d in delta), lost=sum(d<0 for d in delta))
            arms[name] = out
        result[tag] = arms
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refined", action="store_true")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new report outside the bank")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    panel = json.loads(args.matrix.read_text(encoding="utf8"))
    rows = evaluate(codec, args.bank, panel["sources"], refined=args.refined)
    report = dict(checkpoint=codec.checkpoint, device=args.device, shift_cents=400,
                  baseline_panel=sha256(args.matrix), refined=args.refined, summary=summarize(rows), cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for name, values in report["summary"].items():
        print(name, {k:round(r["snr"], 3) if name=="native" else
                     (r["low"]["within_50"], r["full"]["within_50"], r["full"]["frames"])
                     for k,r in values.items()})
