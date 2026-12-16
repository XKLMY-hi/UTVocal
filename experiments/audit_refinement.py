"""Compare score-clock refinements on independent scores and singer support.

Choose the checkpoint on the declared validation risk before any held
singer evaluation or waveform rendering. Never pass a measured pitch,
length or phone clock to the score predictor. Keep a separate aligned
external test, where true phone boundaries ARE intentionally provided.
"""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import numpy as np
import torch

from experiments import check_acoustic as ca, evaluate_joint, joint_panel as jp, refine_score as rs
from experiments import joint_auxiliary as aux, joint_examples as ex, joint_scores as sc
from experiments import refine_data as rd, voicing_evidence as voice
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def compare_pitch(audio, plan, target):
    """Score the requested F0 and separately the reference performance."""
    if plan.lead%HOP or len(audio) != plan.samples+plan.lead or not np.isfinite(audio).all():
        raise ValueError("Invalid waveform or grid")
    n = len(target.frames)
    start = plan.lead//HOP
    tail = audio[plan.lead:plan.lead+n*HOP]
    wave = np.pad(tail, (0, n*HOP-len(tail)))
    requested = plan.pitch[start:start+n]
    meters = replace(plan, lead=0, pitch=np.pad(requested, (0, n-len(requested)), mode="edge"))
    hz, t, err = ca.measure_pitch(wave, meters)
    if (len(hz) != len(target.f0)
            or not np.array_equal(t, np.arange(len(hz))*voice.prepare_pitch.STEP+voice.prepare_pitch.WINDOW//2)):
        raise ValueError("Pitch clock mismatch")
    ref = target.f0
    known = abs(ref[:, 0]-ref[:, 1]) <= 35.
    cents = 1200.*np.log2(hz/440.)
    ref_error = np.where(known, cents-ref.mean(1), np.nan)
    return err, ref_error


def sound(codec, prediction, row):
    audio = perf.synthesize(codec, prediction, kind="noise")
    peak = float(abs(audio).max())
    errors, reference = compare_pitch(audio, prediction.plan, row)
    padded = np.pad(audio, (0, -len(audio)%(4*HOP)))
    measured = ac.analyze(padded, version=ac.REFINED)[:len(audio)//HOP]
    output = sc.match(measured, prediction.plan.lead, len(row.frames))
    return output, errors, reference, peak


def compare(song, frames, errors=None, ref=None):
    row = song.target
    timeline = song.proposed().sequence
    result = voice.compare(row, song.items, frames, timeline, errors)
    if ref is not None:
        observed = voice.compare(row, song.items, frames, timeline, ref)
        for name in ("confirmed", "weak_agree"):
            result[name].update(real_hit=observed[name]["hit"], real_octave=observed[name]["octave"])
    return result


def verify(args):
    parent, log = evaluate_joint.verified(args.parent, args.data, args.field, args.device)
    models = {args.parent.name:parent}
    weights = {args.parent.name:log["sha256"]}
    risks = {}
    for path in args.runs:
        if path.name in models:
            raise ValueError("Use unique run names")
        model, log = rs.verified(path, args)
        if not np.array_equal(model.table, parent.table):
            raise ValueError("Expected the same training templates")
        weights[path.name] = log["sha256"]
        models[path.name] = model
        risks[path.name] = log["best"]
    primary = min(risks, key=risks.get)
    protocol = dict(training=rs.proof(args), analysis=sha256(Path(__file__)),
                    code={m.__name__:sha256(Path(m.__file__)) for m in (ca, jp, perf)},
                    checkpoint=sha256(args.checkpoint), weights=weights, risks=risks, primary=primary)
    if args.split == "test":
        prior = json.loads(args.valid.read_text(encoding="utf8"))
        if (prior["split"] != "valid" or prior["proof"] != protocol or not prior.get("complete")):
            raise ValueError("Use the same validation study before evaluating the held groups")
    return models, protocol


def score_singer(songs, profiles, models, timing, tuner, codec, render):
    if not songs or not render:
        raise ValueError("Expected score songs and waveform comparisons")
    panel = jp.Panel([r.target for r in songs])
    frames, evidence, peaks = defaultdict(dict), defaultdict(dict), defaultdict(list)
    for song in songs:
        row, items = song.target, song.items
        plan, clock, spans, nuclei = sc.design(items, timing, tuner)
        if plan.lead != song.lead or not np.array_equal(clock.tokens, song.clock.tokens):
            raise ValueError("Inconsistent score conditions")
        for tag, profile in profiles.items():
            if row.singer != profile.singer or row.song in profile.songs or row.split == "train":
                raise ValueError("Overlapping support")
            for name, model in models.items():
                key = name+"/"+tag
                p = model.predict(clock, profile.bank, plan=plan)
                estimate = sc.match(p, plan.lead, len(row.frames))
                frames[key][row.key] = estimate
                evidence[key][row.key] = compare(song, estimate)
                if key in render:
                    pred = perf.Prediction(None, plan, p, spans, nuclei)
                    pcm, err, ref, peak = sound(codec, pred, row)
                    key += "/pcm"
                    peaks[key].append(peak)
                    frames[key][row.key] = pcm
                    evidence[key][row.key] = compare(song, pcm, err, ref)
        print(row.singer, row.key, len(items), flush=True)
    if not {k+"/pcm" for k in render} == set(peaks):
        raise ValueError("Expected all selected waveform arms")
    results = {}
    for name, data in frames.items():
        x = panel.measure(panel.extract(data))
        x["voicing"] = voice.combine(list(evidence[name].values()))
        x["measurements"] = evidence[name]
        if name in peaks:
            x["peak"] = max(peaks[name])
        r = x["all"]
        print(name, round(x["metrics"]["score"], 5), round(x["window_db"], 3),
              r["correct"], "/", r["total"], flush=True)
        results[name] = x
    return dict(results=results, songs=sorted(r.target.song for r in songs),
                notes=sum(len(s.items) for s in songs))


def run(args):
    start = time.perf_counter()
    models, protocol = verify(args)
    primary = protocol["primary"]
    choice = models[primary]
    print("frozen", primary, protocol["risks"], flush=True)
    report = dict(split=args.split, proof=protocol, singers={}, aligned={}, auxiliary={})
    if args.split == "test":
        report.update(validation=sha256(args.valid), reserved=sha256(args.reserved))
    held = aux.make(args.reserved if args.split == "test" else args.vowels,
                    choice.projection, choice.table, args.split)
    for name, model in models.items():
        stats = held.evaluate(model.model, args.device)
        report["auxiliary"][name] = stats
        print(name, args.split, [s["model"]["summary"] for s in stats.values()], flush=True)
    if args.split == "test":
        for singer in ex.EVALUATION:
            panel, bank, hidden, layers = jp.load(args.data, singer, choice.projection, args.split)
            group = report["aligned"][singer] = dict(index=sha256(args.data/singer/"index.json"),
                                                      support=sorted(bank.songs), results={})
            for name, model in models.items():
                results = jp.ablations(panel, model, bank, hidden, {singer:layers})
                group["results"][name] = results
                print("aligned", singer, name, round(results["full"]["window_db"], 3), flush=True)
    profiles = rd.banks(choice.projection, args.data)
    rows, coverage = rd.scores(args, args.split)
    report["coverage"] = coverage
    timing, tuner = rd.Timing.load(args.timing), rd.Tuner.load(args.tuner)
    codec = V2Codec(args.checkpoint, args.device)
    render = (args.parent.name+"/full", primary+"/single", primary+"/full")
    for s in ex.TRAIN:
        songs = [r for r in rows if r.target.singer == s]
        group = {tag:bank[s] for tag, bank in profiles.items()}
        result = score_singer(songs, group, models, timing, tuner, codec, render)
        report["singers"][s] = result
    if args.split == "valid":
        for path in args.runs:
            info = json.loads((path/"report.json").read_text(encoding="utf8"))
            for bank in ("single", "full"):
                selected = next(r for r in info["history"] if r["step"] == info["best_step"])
                check = selected["by_bank"][bank]
                for s in ex.TRAIN:
                    expected = check["speakers"][s]["score"]
                    got = report["singers"][s]["results"][path.name+"/"+bank]["metrics"]["score"]
                    if abs(expected-got) > 1.e-5:
                        raise ValueError("Reconstructed validation score differs from training")
    report.update(elapsed_s=time.perf_counter()-start, complete=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    rs.common(ap)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--valid", type=Path)
    ap.add_argument("--reserved", type=Path)
    args = ap.parse_args()
    if (args.out.exists() or any((args.split == "test") != bool(x) for x in (args.valid, args.reserved))
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.nit, args.pjs))):
        ap.error("Use a new path. Test requires both the matching validation report and reserved singers")
    torch.set_num_threads(1)
    report = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False, ensure_ascii=False)
