"""Evaluate two fixed Japanese fields on the local ACV and Kodoku panels.

Read-only numerical evaluation. No training, output spectra, reference
profiles or waveforms. Neither external singer set contributed parameters.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import aligned_cache as cache, frequency_data as fd, japanese_field as jp
from experiments import kodoku_refs as kd, measure_tract as ev
from utvocal.joint import tract as tr
from utvocal.provenance import sha256


class Comparison:
    def __init__(self, baseline, fields):
        self.baseline = baseline
        self.fields = fields

    def calibrate(self, refs, hidden):
        # Remove the requested vowel before any frequency or pitch statistics.
        selected = [r for r in refs if r.vowel != hidden]
        classic = self.baseline.calibrate(refs, hidden)
        return classic, {k:m.prepare(selected) for k, m in self.fields.items()}

    def predict(self, profiles, target):
        baselines = self.baseline.predict({k:p[0] for k, p in profiles.items()}, target)
        result = {k:baselines[k] for k in ("bare", "warp4", "warp5")}
        for name, m in self.fields.items():
            # Only read the held row of each leave-one-out prediction.
            rows = np.stack([profiles[v][1][name][j] for j, v in enumerate(tr.VOWELS)])
            full = profiles[None][1][name]
            result[name+"4"] = ev.bound(m.predict(target, ev.INDICES, rows))
            result[name+"5"] = ev.bound(m.predict(target, ev.INDICES, full))
        return result


def load_fields(folder, root):
    fields, provenance = {}, {}
    for kind in ("plain", "harmonic"):
        path = folder/(kind+"-0.5.json")
        field, info = tr.Field.load(path)
        if (field.harmonic != (kind == "harmonic") or info["rate"] != .5
                or info["trainer"] != sha256(Path(jp.__file__))
                or set(info["additions"]) != set(jp.SINGERS)
                or any(info["additions"][s]["index"] != sha256(root/s/"index.json") for s in jp.SINGERS)):
            raise ValueError("Expected the fixed two-singer vowel field")
        fields[kind] = field
        provenance[kind] = dict(sha256=sha256(path), proof=info)
    return fields, provenance


def run(args):
    fields, proof = load_fields(args.fields, args.joint)
    acv = {"acv001":fd.halves(args.joint, "acv001")}
    results = {}
    for label, field in fields.items():
        results[label] = ev.evaluate(acv, {"acv001":field})["acv001"]
    voice = kd.perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner)
    prior, _ = kd.sp.SingerPrior.load(args.prior)
    songs, counts = kd.catalog(args.data)
    models = Comparison(kd.Frozen(voice, prior), fields)
    folds, rows, predicted, truth = kd.evaluate(songs, models)
    pairs = kd.identity(rows, predicted, truth)
    variation = kd.sensitivity(rows, predicted)
    sd = {k:float(kd.general.cluster((r["singer"], r["systems"][k]["sd"]) for r in variation).mean())
          for k in rows[0]["systems"]}
    summary = {name:kd.panel_summary(rows, predicate) for name, predicate in (
        ("all", lambda s, t:True), ("cross", lambda s, t:s != t), ("octave", lambda s, t:abs(s-t) >= 12),
        ("up", lambda s, t:t-s >= 12), ("down", lambda s, t:s-t >= 12))}
    return dict(inputs=proof, panel=sha256(args.data/"index.json"), study=sha256(Path(__file__)),
                base=voice.models, timing=sha256(args.timing), tuner=sha256(args.tuner),
                acv001=results, credits=[cache.module("acv001").CREDIT, kd.kd.CREDIT],
                observations=counts, folds=folds, variation=sd, summary=summary,
                identity=kd.paired_summary(pairs),
                identity_octave=kd.paired_summary([p for p in pairs if abs(p["source"]-p["target"]) >= 12]),
                cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("joint", "fields", "data", "frame", "temporal", "timing", "tuner", "prior", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve())
                                for p in (args.data, args.joint, args.fields)):
        parser.error("Use a fresh report outside the input directories")
    torch.set_num_threads(1)
    result = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2, ensure_ascii=False)
    for name, info in result["summary"].items():
        if info:
            print(name, info["singers"], info["cells"])
            print({k:(round(v["mae"], 3), round(v["vowel"], 3)) for k, v in info["systems"].items()})
