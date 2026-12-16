"""Isolate high-F0 measurement bias from synthesis failure on held-out Japanese CVs.

The gallery is for scoring only. Preserve every untransformed result, then
apply the requested-pitch observation matrix to *all five* candidate vowels.
Also score independent natural recordings and a perfect-envelope control.
"""
import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import bank_scaling as bs, joint_bank as jb
from utvocal import code_texture
from utvocal.joint import render, scaling as sc, tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def matrix(plan, ctx):
    # Use only the host's target pitch at the same 16 centers as analysis.
    ix = ctx[:, jb.wave.MARGIN:2*jb.wave.MARGIN]
    note = 69.+plan.pitch[ix].astype(float)/100.
    return tr.operator(note).mean(1)


def libraries(layer):
    """The row-matched panel and an independent leave-one-consonant-out panel."""
    recorded = tr.zero_gain(np.stack([[layer.targets[k, v].envelope for v in tr.VOWELS] for k in jb.ROLES]))
    other = (recorded.sum(0, keepdims=True)-recorded)/(len(recorded)-1)
    return recorded, other


def compare(x, active, gallery, v):
    if (x.shape != (len(active), tr.N) or gallery.shape != (len(active), tr.K, tr.N)
            or not np.isfinite(x).all() or not np.isfinite(gallery).all()):
        raise ValueError("Invalid evaluation panel")
    distance = abs(x[:, None]-gallery).mean(-1)*tr.DB
    wanted = distance[:, v]
    runner = np.delete(distance, v, axis=1).min(1)
    picked = np.where(active & ((distance == distance.min(1, keepdims=True)).sum(1) == 1), distance.argmin(1), -1)
    return [dict(db=float(err), margin=float(next_err-err), correct=bool(best == v),
                 nearest=tr.VOWELS[best] if best != -1 else "_")
            for err, next_err, best in zip(wanted, runner, picked, strict=True)]


def clip_low(base, matrix):
    """Predict what the harmonic sampling step alone would make measurable."""
    return np.einsum("tij,tj->ti", matrix, base)


def summarize(rows):
    sections = defaultdict(list)
    for r in rows:
        for key in ("all", r["vowel"], r["layer"]):
            sections[(r["n"], r["shift"], key)].append(r)
    result = {}
    for (n, shift, key), data in sections.items():
        summary = dict(count=len(data), hits=sum(x["hits"] for x in data),
                       residual_db=float(np.mean([x["residual_db"] for x in data])))
        for label in data[0]["scores"]:
            group = [x["scores"][label] for x in data]
            summary[label] = dict(correct=sum(int(x["correct"]) for x in group),
                                  margin=float(np.mean([x["margin"] for x in group])),
                                  db=float(np.mean([x["db"] for x in group])))
        result[f"{n}/{shift}/{key}"] = summary
    return result


def base_case(n, shift, layer, vowel, pred, ctx, codec, texture, upper, old):
    v = tr.VOWELS.index(vowel)
    edited = jb.edit(pred, shift)
    control, active, _, _ = jb.controls(edited, ctx)
    wave, valid, pitch, _ = jb.response(codec, edited, ctx, texture, upper)
    measure = matrix(edited.plan, ctx)
    projected = clip_low(control, measure)
    same, other = libraries(layer)
    real = same[:, v]
    ideal = clip_low(real, measure)
    responses = dict(control=(control, active), projected=(projected, active), pcm=(wave, valid),
                     recording=(real, np.ones(len(real), bool)), ideal=(ideal, np.ones(len(real), bool)))
    outcomes = {}
    for library, original in (("matched", same), ("independent", other)):
        adjusted = np.einsum("tij,tkj->tki", measure, original)
        for key, (x, ok) in responses.items():
            outcomes[library+"/"+key+"/fixed"] = compare(x, ok, original, v)
            outcomes[library+"/"+key+"/adjusted"] = compare(x, ok, adjusted, v)
    rows = []
    for i, role in enumerate(jb.ROLES):
        scores = {label:r[i] for label, r in outcomes.items()}
        hits = round(float(pitch[i])*8)
        if old:
            check = old[layer.key, role, vowel][f"selected100.{n}/{shift}"]
            pick = scores["matched/pcm/fixed"]
            if (hits != check["hits"] or check["vowel"] != pick["correct"] or check["prediction"] != pick["nearest"]
                    or abs(check["db"]-pick["db"]) > .0005):
                raise ValueError("Frozen PCM measurement changed")
        rows.append(dict(layer=layer.key, role=role, vowel=vowel, n=n, shift=shift, hits=hits,
                         scores=scores, residual_db=float(abs(wave[i]-projected[i]).mean()*tr.DB)))
    return rows


def run(a):
    tic = time.perf_counter()
    groups = jb.collect(a.tyc, a.cv)
    voice = render.Engine(a.joint_model, a.field, a.timing, a.tuner, correction="mean100", device=a.device)
    estimator = sc.Estimator(voice.prior.projection.field, sc.Atlas.load(a.atlas))
    codec = V2Codec(a.checkpoint, a.device)
    texture = code_texture.load(codec, "flow8", a.code_model)
    upper = code_texture.Upper.load(codec, a.upper_model)
    prior = json.loads(a.frozen.read_text(encoding="utf8"))
    if (prior["proof"]["atlas"] != sha256(a.atlas) or prior["proof"]["strength"] != estimator.regularization
            or prior["proof"]["script"] != sha256(Path(bs.__file__))
            or prior["proof"]["estimator"] != sha256(Path(sc.__file__))):
        raise ValueError("Different calibration")
    records = {(x["layer"], x["role"], x["vowel"]):x["scores"] for x in prior["records"]}
    if len(records) != 495:
        raise ValueError("Need the frozen 495-CV report")
    rows = []
    for layer in groups.values():
        for vowel in tr.VOWELS:
            score = jb.request(layer.midi, vowel)
            state = voice.preview(score)
            ctx = jb.window(score)
            for n, hidden in ((4, vowel), (5, None)):
                refs = [r for r in layer.references if r.vowel != hidden]
                private, _ = estimator.choose(refs, voice.proof["field"])
                engine = copy(voice)
                engine.bank = private.bank(engine)
                pred = engine.prepare(score, state)
                for shift in (0, 1200, -1200):
                    rows.extend(base_case(n, shift, layer, vowel, pred, ctx, codec, texture, upper, records))
        print(layer.key, len(rows), round(time.perf_counter()-tic, 1), flush=True)
    return dict(sources={k:sha256(x) for k, x in vars(a).items() if isinstance(x, Path) and x.is_file()},
                script=sha256(Path(__file__)), geometry=sha256(Path(tr.__file__)),
                device=a.device, summary=summarize(rows), records=rows, seconds=time.perf_counter()-tic)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tyc", "cv", "joint-model", "field", "timing", "tuner", "checkpoint",
                 "code-model", "upper-model", "atlas", "frozen", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or any(args.out.resolve().is_relative_to(x.resolve()) for x in (args.tyc, args.cv))):
        p.error("Choose a fresh report outside the banks")
    torch.set_num_threads(1)
    output = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(output, f, allow_nan=False, ensure_ascii=False)
