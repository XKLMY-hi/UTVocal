"""Test the aligned acoustic prior from written scores alone, with a fixed bank.

Use an identical score, timing predictor, F0 predictor and 48 kHz synthesis
path for all arms. The measured phone labels and the query clip length enter
the scorer only. Output numeric evidence, never query or generated recordings.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import evaluate_joint, joint_examples as ex, joint_panel as jp, joint_scores as sc
from experiments.check_acoustic import measure_pitch
from utvocal import analysis_v2 as ac, bank_timbre, performance as perf, vowel_profile as vp
from utvocal.dsp import HOP, SR
from utvocal.joint import tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


REGISTER = 63


def layer_reference(window, tracks):
    row = tracks[window.clip]
    part = row.frames[window.frame:window.frame+bank_timbre.WINDOW]
    if row.split != "train" or len(part) != bank_timbre.WINDOW:
        raise ValueError("Only independent training support clips are eligible")
    source = hashlib.sha256(f"{row.source}/{window.frame}".encode()).hexdigest()
    return bank_timbre.Reference(tr.VOWELS[window.vowel], window.note, window.value[:tr.N].copy(),
                                 source, window.frame, len(part), float(part[:, ac.STRENGTH].mean()),
                                 float(np.ptp(part[:, ac.PITCH])))


def references(root, singer, projection, classic):
    tracks = {r.key:r for r in ex.cache.read(root/singer, singer, "train")}
    obs = [w for r in tracks.values() for w in ex.fd.measurements(r)]
    single = ex.single_layer(obs, REGISTER)
    refs = tuple(layer_reference(w, tracks) for w in single)
    old = vp.Profile.fit(classic, refs)
    sparse = ex.profile(projection, single, name="matched")
    dense = ex.profile(projection, obs)
    np.testing.assert_allclose(sparse.code, projection.field.prepare(refs), atol=1.e-10)
    return old, sparse, dense, sorted({r.song for r in tracks.values()})


def estimates(models, old, refs, items):
    old_profile, sparse, dense, _ = refs
    plan, clock, spans, nuclei = sc.design(items, old.timing, old.tuner)
    original = perf.Prediction(None, plan, old.predict(plan), spans, nuclei)
    candidates = {"original":original, "warp":old_profile.apply(old, original)}
    for name, model in models.items():
        banks = (("bare", None),) if model.model.mode == "bare" else (("single", sparse.bank), ("full", dense.bank))
        for tag, bank in banks:
            predicted = model.predict(clock, bank, plan=plan)
            candidates[name+"/"+tag] = replace(original, controls=predicted)
    return candidates


def evaluate_pitch(audio, prediction, row, items):
    """Align independent meter centers including possible negative predicted pre-roll."""
    plan = prediction.plan
    if plan.lead%HOP or len(audio) != plan.samples+plan.lead:
        raise ValueError("Unexpected prediction duration")
    # The assessment grid spans the entire true recording. Fill missing audio
    # with zeros. Goals outside the written notes do not enter the denominator.
    n = len(row.frames)
    lead = plan.lead//HOP
    tail = audio[plan.lead:plan.lead+n*HOP]
    aligned = np.pad(tail, (0, n*HOP-len(tail)))
    target = plan.pitch[lead:lead+n]
    nominal = replace(plan, lead=0, pitch=np.pad(target, (0, n-len(target)), mode="edge"))
    hz, t, err = measure_pitch(aligned, nominal)
    idx = np.maximum(0, np.searchsorted([m.start for m in items], t, side="right")-1)
    age = t-np.array([m.start for m in items])[idx]
    left = np.array([m.end for m in items])[idx]-t
    select = (age >= .080*SR) & (left > .080*SR)
    strong = (row.frames[:, ac.STRENGTH] >= .80) & (row.frames[:, ac.LEVEL] > np.log(.008)/5)
    count = np.lib.stride_tricks.sliding_window_view(strong, SR//20//HOP)[::2].sum(1)
    if len(count) != len(hz):
        raise ValueError("Pitch clock drift")
    result = {}
    for label, use in (("all", select), ("stable", select & (count == 10)), ("weak", select & (count == 0))):
        result[label] = dict(total=int(use.sum()), hit=int((err[use] <= 50).sum()),
                             missed=int((~np.isfinite(err[use])).sum()),
                             octave=int((abs(err[use]-1200.) <= 50.).sum()))
    return result


def synthesize(codec, prediction, row, items):
    audio = perf.synthesize(codec, prediction, kind="noise")
    peak = float(abs(audio).max())
    pitch = evaluate_pitch(audio, prediction, row, items)
    padded = np.pad(audio, (0, -len(audio)%(4*HOP)))
    measured = ac.analyze(padded, version=ac.REFINED)[:len(audio)//HOP]
    return sc.match(measured, prediction.plan.lead, len(row.frames)), dict(pitch=pitch, peak=peak)


def summarize(panel, frames, wave):
    result = {}
    for name, predictions in frames.items():
        metrics = panel.measure(panel.extract(predictions))
        if name in wave:
            scores = list(wave[name].values())
            metrics["peak"] = max(q["peak"] for q in scores)
            metrics["pitch"] = {
                group:{k:sum(q["pitch"][group][k] for q in scores) for k in row}
                for group, row in scores[0]["pitch"].items()}
            metrics["measurements"] = wave[name]
        result[name] = metrics
    return result


def run(args):
    projection, _ = ex.field_from(args.field, args.data)
    legacy = perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner, args.device)
    if legacy.proof["panel"] != sha256(args.nit/"index.json"):
        raise ValueError("Use the same notated NIT data as the original acoustic model")
    if len({p.name for p in args.runs}) != len(args.runs):
        raise ValueError("Use distinct joint candidates")
    models, proofs = {}, {}
    for path in args.runs:
        model, log = evaluate_joint.verified(path, args.data, args.field, args.device)
        models[path.name] = model
        proofs[path.name] = log["sha256"]
    codec = V2Codec(args.checkpoint, args.device) if args.render else None
    previous = json.loads(args.valid.read_text(encoding="utf8")) if args.valid else None
    common = dict(models=proofs, original=legacy.models, timing=sha256(args.timing), tuner=sha256(args.tuner),
                  field=sha256(args.field), checkpoint=sha256(args.checkpoint) if codec else None,
                  study=sha256(Path(__file__)), register=REGISTER, render=sorted(args.render),
                  helpers={m.__name__:sha256(Path(m.__file__)) for m in (sc, jp, vp, perf)})
    if args.split == "test" and (not previous or previous["split"] != "valid"
                                 or previous["proof"] != json.loads(json.dumps(common))):
        raise ValueError("Freeze the same candidate and rendering protocol on validation first")
    report = dict(proof=common, split=args.split, singers={})
    start = time.perf_counter()
    for singer in ex.TRAIN:
        refs = references(args.data, singer, projection, legacy)
        if singer == "nit":
            scores, info = sc.nit_inputs(args.nit, args.split)
        else:
            scores, info = sc.pjs_inputs(args.pjs, args.split)
        targets = [row for row in ex.cache.read(args.data/singer, singer, args.split) if row.key in scores]
        if (set(scores) != {r.key for r in targets}
                or set(refs[-1]) & {r.song for r in targets} or not scores):
            raise ValueError("Missing or overlapping query songs")
        panel = jp.Panel(targets)
        frames, wave = defaultdict(dict), defaultdict(dict)
        for row in targets:
            items = scores[row.key]
            candidates = estimates(models, legacy, refs, items)
            if not set(args.render).issubset(candidates):
                raise ValueError("Unknown score arm")
            for name, p in candidates.items():
                frames[name][row.key] = sc.match(p.controls, p.plan.lead, len(row.frames))
                if name in args.render:
                    measured, stats = synthesize(codec, p, row, items)
                    frames[name+"/pcm"][row.key] = measured
                    wave[name+"/pcm"][row.key] = stats
            print(singer, row.key, len(items), round(time.perf_counter()-start, 1), flush=True)
        result = summarize(panel, frames, wave)
        report["singers"][singer] = dict(results=result, notes=sum(map(len, scores.values())),
                                         songs=sorted(scores), coverage=info, support=refs[-1])
        for name, r in result.items():
            print(singer, name, round(r["metrics"]["score"], 4), round(r["window_db"], 3),
                  r["all"]["correct"], "/", r["all"]["total"], flush=True)
    report["elapsed_s"] = time.perf_counter()-start
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "field", "nit", "pjs", "frame", "temporal", "timing", "tuner", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--split", choices=("valid", "test"), required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--render", nargs="+", default=[])
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--valid", type=Path)
    args = ap.parse_args()
    if (args.out.exists() or bool(args.render) != bool(args.checkpoint)
            or (args.split == "test") != bool(args.valid)
            or any(args.out.resolve().is_relative_to(folder.resolve()) for folder in (args.data, args.nit, args.pjs))):
        ap.error("Use a new report and pair --render with --checkpoint. Test requires --valid.")
    torch.set_num_threads(1)
    result = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
