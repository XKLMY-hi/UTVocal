"""Numerical evaluation of full 48 kHz score renders on disjoint Kodoku songs.

Local noncommercial research. Inputs from evaluation performances are never
passed to the generator. No bank, waveform or per-frame data are exported.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import joint_held as jh, phrase_audio as pa
from utvocal import code_texture, performance as perf
from utvocal.dsp import SR, HOP
from utvocal.joint import energy, recenter, render, tract as tr
from utvocal.joint.options import Transitions
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def analysis(table, x, local, target_motion):
    y, valid = jh.jp.diag.features(x, local)
    labels = np.asarray(table["v"])
    z = jh.jp.diag.compare_labels(*[np.array([], dtype=int)]*3)
    if "templates" in table:
        pred = jh.jp.diag.retrieve(y, valid, table["templates"])
        z = jh.jp.diag.compare_labels(labels, table["real"], pred)
    error = abs(y-table["y"]).mean(-1)*tr.DB
    actual = pa.motion(x, local)
    stats = dict(window_db=float(error.mean()), motion=float(actual.mean()),
                 target_motion=float(target_motion.mean()), motion_error=float(abs(target_motion-actual).mean()))
    if z["total"]:
        stats.update(hit=z["correct"]/z["total"], real_rate=z["recorded"]/z["total"])
    return dict(labels=z, scores=stats), error


def upstream(plan, script, spans, nuclei, voice, bank):
    y = voice.prior.predict(script, bank, plan=plan)
    y = recenter.adjust(y, script, bank, .75)
    return perf.Prediction(None, plan, y, spans, nuclei)


def evaluated(s, tab, banks, models, original):
    voice, tuner, codec, texture, upper, carriers = models
    items = tuple(x for e in s.row.events if (x := jh.kd.general.item(e)) is not None)
    plan, script, spans, nuclei = jh.sc.design(items, voice.timing, tuner)
    if plan.lead != s.lead or not np.array_equal(script.state, s.score.state):
        raise ValueError("Unexpected alteration of score timing")
    frames = len(s.frames)
    rows, local = pa.indices(tab["windows"], frames)
    movement = pa.motion(s.frames[rows], local)
    values, errors, sizes = {}, {}, []
    for name, bank in banks.items():
        pred = upstream(plan, script, spans, nuclei, voice, bank)
        controls = jh.sc.match(pred.controls, plan.lead, frames)
        samples, intervals = pa.audio(pred, codec, texture, upper, carriers)
        sizes = [b-a for a,b in intervals]
        for k in ("control", *samples):
            if k == "control":
                x = controls[rows]
            else:
                aligned = pa.align(samples[k], pred, frames)
                x = pa.analyze(aligned, rows)
            detail, err = analysis(tab, x, local, movement)
            if name == "own":
                if k != "control":
                    detail["pitch"] = pa.evidence(aligned, tab["windows"], pred)
                    detail["peak"] = float(abs(samples[k]).max())
                values[k], errors[k] = detail, err
            else:
                delta = err-errors[k]
                values[k]["scores"].update(swap_db=float(delta.mean()), swap_win=float(.5+.5*np.sign(delta).mean()))
    old = original["results"]["score/mean75/single"]
    current = values["control"]
    if (old["labels"] != current["labels"]
            or abs(old["scores"]["window_db"]-current["scores"]["window_db"]) > .0005
            or abs(old["scores"].get("swap_db",0.)-current["scores"].get("swap_db",0.)) > .0005):
        raise ValueError("Old controls failed to reproduce")
    return dict(results=values, key=s.row.key, singer=original["singer"], fold=original["fold"],
                register=original["register"], rival=original["rival"], windows=len(tab["windows"]),
                segments=len(sizes), longest=max(sizes)*HOP/SR, samples=plan.samples)


def prepare(a):
    inputs = {k:sha256(p) for k,p in vars(a).items() if isinstance(p,Path) and p.is_file()}
    before = json.loads(a.prior.read_text(encoding="utf8"))
    expected = sha256(a.held/"index.json")
    if (before["proof"]["panel"] != expected or before["proof"]["script"] != sha256(Path(jh.__file__))
            or before["proof"]["weights"]["aux"] != inputs["joint_model"]):
        raise ValueError("Different panel or acoustic model")
    voice = render.Engine(a.joint_model, a.field, a.timing, a.tuner, correction="mean75", device=a.device)
    tuner = Transitions.load(a.intonation, voice.proof["tuner"])
    codec = V2Codec(a.checkpoint, a.device)
    texture = code_texture.load(codec, "flow8", a.code_model)
    upper = code_texture.Upper.load(codec, a.upper_model)
    carriers = {"legacy":codec.model.carrier}
    energy.configure(codec, "limit")
    carriers["limit"] = codec.model.carrier
    codec.model.carrier = carriers["legacy"]
    proof = dict(inputs=inputs, panel=expected, script=sha256(Path(__file__)),
                 code={m.__name__:sha256(Path(m.__file__)) for m in
                       (jh, pa, jh.kd, jh.sc, jh.jp, jh.jp.diag, energy, recenter, perf, code_texture)})
    return {r["key"]:r for r in before["cases"]}, proof, (voice,tuner,codec,texture,upper,carriers)


def run(a):
    tic = time.perf_counter()
    old, proof, models = prepare(a)
    voice = models[0]
    proj = voice.prior.projection
    data = {r.key:r for r in jh.kd.kd.read(a.held)}
    seen = Counter()
    panels, skipped = jh.groups({k:jh.kd.observe(row,seen) for k,row in data.items()})
    results = []
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i,case in enumerate(panels):
        case.check()
        match = jh.rival(case, panels)
        banks = dict(own=proj.bank(proj.field.prepare(case.sparse)))
        if match is not None:
            if (case.singer == match.singer or case.register != match.register or case.fold != match.fold
                    or set(case.targets) & set(match.references)):
                raise ValueError("Wrong reference comparison")
            banks["rival"] = proj.bank(proj.field.prepare(match.sparse))
        questions = {k:jh.Query.make(data[k], voice.timing, voice.tuner) for k in case.targets}
        tables = jh.test_windows(questions)
        for key,song in questions.items():
            r = old[key]
            if (case.singer, case.fold, case.register, match.singer if match else None) != (
                    r["singer"],r["fold"],r["register"],r["rival"]):
                raise ValueError("Mismatched evaluation")
            results.append(evaluated(song, tables[key], banks, models, r))
        print(i+1,len(results),round(time.perf_counter()-tic,1),flush=True)
        if a.smoke:
            break
    if not a.smoke and (len(results) != len(old) or set(old) != {r["key"] for r in results}
                        or sum(r["windows"] for r in results) != 9574):
        raise ValueError("Incomplete held-out evaluation")
    return dict(credit=jh.kd.kd.CREDIT, device=a.device, proof=proof, smoke=a.smoke,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if a.device=="cuda" else None,
                excluded=skipped, summary=jh.summarize(results), cases=results, seconds=time.perf_counter()-tic)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("joint-model","field","timing","tuner","intonation","checkpoint","code-model","upper-model",
                "held","prior","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", choices=("cuda","cpu"), default="cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".json" or args.out.resolve().is_relative_to(args.held.resolve()):
        p.error("Choose a fresh output outside the local research corpus")
    torch.set_num_threads(1)
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False)
