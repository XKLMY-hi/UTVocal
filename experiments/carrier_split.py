"""Trace the gap between harmonic observation and decoded high-F0 vowels.

All branches share a frozen prediction, requested pitch, seed and full score.
Only the upper-band repair, residual, and 4-6 kHz power correction vary.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import pitch_gallery as pg, joint_bank as jb
from utvocal import performance as perf, code_texture, v2
from utvocal.dsp import HOP
from utvocal.joint import scaling as sc, render, tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def requests(voice, estimator, layer):
    for vowel in tr.VOWELS:
        score = jb.request(layer.midi, vowel)
        state = voice.preview(score)
        ctx = jb.window(score)
        for n, hidden in ((4, vowel), (5, None)):
            refs = [r for r in layer.references if r.vowel != hidden]
            if len(refs) != n:
                raise ValueError("Wrong reference count")
            private, _ = estimator.choose(refs, voice.proof["field"])
            if hidden is not None and private.coverage[tr.VOWELS.index(hidden)]:
                raise ValueError("Hidden target")
            engine = copy(voice)
            engine.bank = private.bank(engine)
            yield vowel, n, engine.prepare(score, state), ctx


def measures(audio, pred, ctx):
    x = pred.gate(audio[0].cpu().numpy()).reshape(-1, HOP)[ctx].reshape(len(ctx), -1)
    return jb.wave.analyze(x, pred.plan.pitch[ctx])


@torch.inference_mode()
def branches(codec, edited, ctx, texture, upper):
    p = torch.tensor(edited.controls, dtype=torch.float32, device=codec.device)[None]
    f0 = torch.tensor(edited.plan.pitch, dtype=torch.float32, device=codec.device)[None, :, None]
    residual = perf.residual(codec, p, texture, 421)
    full = upper.apply(codec, p, residual, f0)
    model = codec.model
    if not model.carrier.anchored:
        raise ValueError("Expected the trained anchored codec")
    # Compute residual exactly once before changing the oscillator.
    spectra = dict(complete=full, no_upper=residual, dry=torch.zeros_like(residual))
    responses = {}
    for anchored in (True, False):
        model.carrier.anchored = anchored
        try:
            for name, spec in spectra.items():
                if not anchored and name == "no_upper":
                    continue
                wave = codec.render(spec, p, f0, None, None)
                responses[("anchored" if anchored else "point")+"/"+name] = measures(wave, edited, ctx)
        finally:
            model.carrier.anchored = True
    return responses


def references(libraries, measure, high=None):
    result = {}
    for kind, value in zip(("matched", "independent"), libraries, strict=True):
        result[kind+"/fixed"] = value
        result[kind+"/adjusted"] = np.einsum("tij,tkj->tki", measure, value)
    if high is not None:
        result["matched/octave"], result["independent/octave"] = high
    return result


def describe(x, active, pitch, octave, projected, refs, v):
    outcomes = {label:pg.compare(x, active, gallery, v) for label, gallery in refs.items()}
    rows = []
    for i in range(len(x)):
        diff = (x[i]-projected[i])*tr.DB
        rows.append(dict(hits=round(float(pitch[i])*8), octave=round(float(octave[i])*8),
                         residual_db=float(abs(diff).mean()), active=bool(active[i]),
                         difference=diff.round(5).tolist(), scores={k:r[i] for k, r in outcomes.items()}))
    return rows


def check_frozen(old, new):
    if new["hits"] != old["hits"] or abs(new["residual_db"]-old["residual_db"]) > .0005:
        raise ValueError("Different decoded response")
    for key, val in new["scores"].items():
        if key.endswith("/octave"):
            continue
        other = old["scores"][key.replace("/", "/pcm/")]
        if (val["nearest"] != other["nearest"] or abs(val["db"]-other["db"]) > .0005
                or abs(val["margin"]-other["margin"]) > .001):
            raise ValueError("Different score")


def source(a):
    old = json.loads(a.frozen.read_text(encoding="utf8"))
    paths = {k:sha256(x) for k,x in vars(a).items() if isinstance(x, Path) and x.is_file()}
    if (old["script"] != sha256(Path(pg.__file__)) or old["geometry"] != sha256(Path(tr.__file__))
            or old["device"] != a.device or any(paths.get(k) != v for k,v in old["sources"].items() if k != "frozen")):
        raise ValueError("Need matching gallery, device and models")
    prior = {(r["layer"], r["vowel"], r["n"], r["shift"], r["role"]):r for r in old["records"]}
    if len(prior) != 2970:
        raise ValueError("Incomplete original report")
    proof = dict(inputs=paths, device=a.device, code={x.__name__:sha256(Path(x.__file__))
                                                    for x in (sc, pg, jb, perf, v2, tr)})
    return prior, proof


def prepare(a):
    voice = render.Engine(a.joint_model, a.field, a.timing, a.tuner, correction="mean100", device=a.device)
    estimator = sc.Estimator(voice.prior.projection.field, sc.Atlas.load(a.atlas))
    codec = V2Codec(a.checkpoint, a.device)
    texture = code_texture.load(codec, "flow8", a.code_model)
    upper = code_texture.Upper.load(codec, a.upper_model)
    return voice, estimator, codec, texture, upper


def run(a):
    tic = time.perf_counter()
    prior, proof = source(a)
    voice, estimator, codec, texture, upper = prepare(a)
    groups = jb.collect(a.tyc, a.cv)
    high = pg.libraries(groups["_B4"])
    records = []
    for layer in groups.values():
        lib = pg.libraries(layer)
        for vowel, n, pred, ctx in requests(voice, estimator, layer):
            v = tr.VOWELS.index(vowel)
            shift = 1200
            edited = jb.edit(pred, shift)
            obs = pg.matrix(edited.plan, ctx)
            refs = references(lib, obs, high if layer.key == "_B3" else None)
            proj = pg.clip_low(jb.controls(edited, ctx)[0], obs)
            responses = branches(codec, edited, ctx, texture, upper)
            variants = {k:describe(*r, proj, refs, v) for k,r in responses.items()}
            for i, role in enumerate(jb.ROLES):
                old = prior[layer.key, vowel, n, shift, role]
                current = {k:r[i] for k,r in variants.items()}
                check_frozen(old, current["anchored/complete"])
                records.append(dict(n=n, role=role, layer=layer.key, vowel=vowel, variants=current))
        print(layer.key, len(records), round(time.perf_counter()-tic, 1), flush=True)
    return dict(proof=proof, shift=1200, script=sha256(Path(__file__)), records=records,
                seconds=time.perf_counter()-tic)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tyc", "cv", "joint-model", "field", "timing", "tuner", "checkpoint",
                 "code-model", "upper-model", "atlas", "frozen", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return p


def save(a, fn, p):
    if (a.out.exists() or a.out.suffix.lower() != ".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc, a.cv))):
        p.error("Choose a fresh report outside the banks")
    torch.set_num_threads(1)
    output = fn(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(output, f, allow_nan=False, ensure_ascii=False)


if __name__ == "__main__":
    parser = arguments()
    save(parser.parse_args(), run, parser)
