"""Compare conservative breath proposals against long notes and breath flags.

The cue arm uses an externally supplied yes/no decision, simulated with the
observed notes containing breath; it is NOT an automatic baseline. Offset,
attack, F0, duration and all acoustic controls still use the score alone.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import audit_refinement as audit, refine_data as rd, refine_score as rs
from experiments import train_breath as tr, joint_scores as sc, joint_panel as jp
from utvocal import performance as perf
from utvocal.joint import phrasing as ph
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def alternatives(breath, timing, items, events):
    if not np.array_equal(events, events.astype(bool)):
        raise ValueError("Oracle cue can only indicate presence")
    marks = timing.predict(items)
    duration = breath.predict(items, marks)
    oracle = breath.predict(items, marks, flags=events.astype(bool))
    return marks, dict(baseline=np.zeros_like(duration), automatic=duration, cue=oracle)


def evaluate(songs, profile, prior, timing, tuner, breath, codec):
    panel = jp.Panel([s.target for s in songs])
    frames, evidence, peaks = defaultdict(dict), defaultdict(dict), defaultdict(list)
    notes = []
    for song in songs:
        row, items = song.target, song.items
        if (row.split == "train" or row.song in profile.songs or profile.singer != row.singer
                or row.singer not in tr.ex.TRAIN):
            raise ValueError("Independent query songs required")
        events = tr.labels(row, items)
        notes.append(tr.Example(row.song, row.singer, row.split, items, events))
        plan, clock, spans, nuclei = sc.design(items, timing, tuner)
        marks, choices = alternatives(breath, timing, items, events > 0.)
        cache = {}
        for name, tails in choices.items():
            key = tails.tobytes()
            script = ph.timeline(items, marks, plan.samples, tails, lead=plan.lead)
            if key not in cache:
                controls = prior.predict(script, profile.bank, plan=plan)
                pred = perf.Prediction(None, plan, controls, spans, nuclei)
                cache[key] = sc.match(controls, plan.lead, len(row.frames)), audit.sound(codec, pred, row)
            values, (pcm, err, ref, peak) = cache[key]
            # Preserve the baseline score masks in every arm. Replacing a
            # vowel by a breath must not shrink the evaluation denominator.
            frames[name][row.key] = values
            evidence[name][row.key] = audit.compare(song, values)
            name += "/pcm"
            peaks[name].append(peak)
            frames[name][row.key] = pcm
            evidence[name][row.key] = audit.compare(song, pcm, err, ref)
        print(row.singer, row.key, int((events > 0.).sum()),
              int((choices["automatic"] > 0).sum()), flush=True)
    results = {}
    for name, data in frames.items():
        result = panel.measure(panel.extract(data))
        result["measurements"] = evidence[name]
        m = result["voicing"] = rd.voice.combine(list(evidence[name].values()))
        if peaks.get(name):
            result["peak"] = max(peaks[name])
        print(name, round(result["metrics"]["score"], 5), "silent", m["silent"]["periodic"],
              "stable", m["stable"]["periodic"], "breath", m["weak_breath"]["periodic"], flush=True)
        results[name] = result
    return notes, results


def run(args):
    start = time.perf_counter()
    prior, info = rs.verified(args.model, args)
    breath, proof = ph.Model.load(args.breath/"breath.json")
    original = json.loads((args.breath/"report.json").read_text(encoding="utf8"))
    if (proof != tr.proof(args) or original["proof"] != proof
            or original["model"] != sha256(args.breath/"breath.json")):
        raise ValueError("Mismatched breath source or weights")
    signature = dict(prior=info["sha256"], breath=original["model"], codec=sha256(args.checkpoint),
                     training=proof, script=sha256(Path(__file__)),
                     code={m.__name__:sha256(Path(m.__file__)) for m in (jp, audit, audit.ca, perf)})
    if args.split == "test":
        previous = json.loads(args.valid.read_text(encoding="utf8"))
        if previous["split"] != "valid" or previous["proof"] != signature:
            raise ValueError("Evaluate the exact same model on validation first")
    rows, coverage = rd.scores(args, args.split)
    profiles = rd.banks(prior.projection, args.data)["full"]
    timing, tuner = rd.Timing.load(args.timing), rd.Tuner.load(args.tuner)
    report = dict(proof=signature, coverage=coverage, split=args.split, singers={},
                  validation=sha256(args.valid) if args.valid else None)
    codec = V2Codec(args.checkpoint, args.device)
    examples = []
    for s in tr.ex.TRAIN:
        songs = [r for r in rows if r.target.singer == s]
        labels, comparisons = evaluate(songs, profiles[s], prior, timing, tuner, breath, codec)
        examples.extend(labels)
        report["singers"][s] = dict(notes=sum(len(r.items) for r in songs), results=comparisons)
    report["events"] = tr.evaluate(examples, breath)
    if args.split == "valid" and report["events"] != original["validation"]:
        raise ValueError("Could not reproduce validation after reloading")
    report["elapsed_s"] = time.perf_counter()-start
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    rs.common(ap)
    for k in ("model", "breath", "checkpoint"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--valid", type=Path)
    args = ap.parse_args()
    if (args.out.exists() or (args.split == "test") != bool(args.valid)
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.nit, args.pjs))):
        ap.error("Use a new report. Provide validation evidence for the test set")
    torch.set_num_threads(1)
    result = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False, ensure_ascii=False)
