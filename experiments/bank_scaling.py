"""Paired evaluation of new registration methods with frozen 48 kHz controls.

Register all alternatives on isolated vowels. Evaluate on separate CVs,
never read CV measurements when choosing a calibration. All audio stays in
memory, output contains numerical diagnostics only.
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

from experiments import joint_bank as jb
from utvocal import code_texture
from utvocal.joint import scaling as sc, profile, render
from utvocal.joint.tract import DB, VOWELS
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def prepare(voice, estimator, layer, hidden):
    refs = [r for r in layer.references if r.vowel != hidden]
    if len(refs) != 5-int(hidden is not None):
        raise ValueError("Incorrect masking")
    field_sha = voice.proof["field"]
    plain = profile.Profile.fit(estimator.field, field_sha, refs)
    moved = estimator.fit(refs, field_sha)
    chosen, report = estimator.choose(refs, field_sha)
    target = moved if report["scaled"] else plain
    if (not np.array_equal(chosen.code, target.code) or plain.coverage != moved.coverage
            or hidden and target.coverage[VOWELS.index(hidden)]):
        raise ValueError("Incorrect selection")
    return dict(original=plain.bank(voice), scaled=moved.bank(voice)), report


def verify(a, groups):
    old = json.loads(a.previous.read_text(encoding="utf8"))
    proof = old["proof"]
    expected = {m.__name__:sha256(Path(m.__file__)) for m in (jb.bt, jb.wave, profile, render,
                jb.recenter, jb.perf, jb.vp, jb.ac, code_texture, jb.score_commands)}
    if (proof["inventory"] != {k:v.inventory for k, v in groups.items()}
            or proof["script"] != sha256(Path(jb.__file__)) or expected != proof["helpers"]
            or proof["device"] != a.device or proof["texture"] != "flow8" or proof["torch"] != str(torch.__version__)
            or proof["numpy"] != np.__version__):
        raise ValueError("The reference, meter, render code or system differs")
    for name, digest in proof["models"].items():
        if name in ("frame", "temporal"):
            continue
        if sha256(getattr(a, name)) != digest:
            raise ValueError("Model mismatch")
    if not {"joint_model", "field", "timing", "tuner", "checkpoint", "code_model", "upper_model"} <= proof["models"].keys():
        raise ValueError("Missing prior model fingerprint")
    return old


def systems(voice, banks, decision, score, state):
    """Compare pressure toward the anchor and calibration separately."""
    worker = copy(voice)
    for key, bank in banks.items():
        worker.bank = bank
        for amount in ("75", "100"):
            worker.anchor = "mean"+amount
            names = [key+amount]
            if decision["scaled"] == (key == "scaled"):
                names.append("selected"+amount)
            yield names, worker.prepare(score, state)


def run(a):
    t0 = time.perf_counter()
    groups = jb.collect(a.tyc, a.cv)
    original = verify(a, groups)
    voice = render.Engine(a.joint_model, a.field, a.timing, a.tuner, device=a.device)
    atlas = sc.Atlas.load(a.atlas)
    keys = original["proof"]["models"]
    if atlas.proof != dict(sources=[keys["frame"], keys["temporal"]], timing=keys["timing"], tuner=keys["tuner"]):
        raise ValueError("Expected an independent Japanese atlas using the prior score weights")
    estimator = sc.Estimator(voice.prior.projection.field, atlas, regularization=a.regularization)
    codec = V2Codec(a.checkpoint, a.device)
    texture = code_texture.load(codec, "flow8", a.code_model)
    upper = code_texture.Upper.load(codec, a.upper_model)
    styles = {k:x for k, x in groups.items() if x.midi == 67}
    prepared, choices = {}, []
    for k, layer in groups.items():
        for hidden in (*VOWELS, None):
            banks, decision = prepare(voice, estimator, layer, hidden)
            prepared[k, hidden] = banks, decision
            choices.append(dict(layer=k, hidden=hidden, **decision))
    old = {(r["layer"], r.get("source", r["layer"]), r["role"], r["vowel"]):r["scores"]
           for label in ("records", "alternate") for r in original[label]}
    if len(old) != 1155:
        raise ValueError("Unexpected number of comparisons")

    records, alternate, source_std, roundoff = [], [], [], []
    for layer in groups.values():
        for vowel in VOWELS:
            score = jb.request(layer.midi, vowel)
            state = voice.preview(score)
            ctx = jb.window(score)
            across = defaultdict(list)
            for origin in jb.ORDINARY if layer.key in jb.ORDINARY else [layer.key]:
                same = origin == layer.key
                pairs = [old[layer.key, origin, k, vowel] for k in jb.ROLES]
                rows = [dict(layer=layer.key, source=origin, role=k, vowel=vowel, scores={}) for k in jb.ROLES]
                for hidden, count in ((vowel, 4), (None, 5)):
                    banks, decision = prepared[origin, hidden]
                    for names, p in systems(voice, banks, decision, score, state):
                        def measure(label, output):
                            scored = jb.judge(output, layer, styles, vowel)
                            for name in names:
                                tag = name+"."+str(count)+"/"+label
                                if label in ("controls", "0"):
                                    across[tag].append(output[0])
                                for row, item, ref in zip(rows, scored, pairs, strict=True):
                                    if name == "original75":
                                        expected = ref["mean75"+str(count)+"/"+label]
                                        # GPU/FFT plans can differ between fresh processes.
                                        # Only continuous dB is tolerant. Every label and
                                        # every pitch, style and activity count must match.
                                        difference = abs(item["db"]-expected["db"])
                                        roundoff.append(difference)
                                        if difference > .0005 or dict(item, db=expected["db"]) != expected:
                                            raise ValueError(f"Cannot reproduce baseline for {tag}: {expected} {item}")
                                    row["scores"][tag] = item

                        measure("controls", jb.controls(p, ctx))
                        for shift in jb.SHIFTS if same else (0,):
                            out = jb.response(codec, jb.edit(p, shift), ctx, texture, upper)
                            measure(str(shift), out)
                (records if same else alternate).extend(rows)
            if layer.key in jb.ORDINARY:
                if any(len(x) != 4 for x in across.values()):
                    raise ValueError("Missing reference measurements")
                source_std.append({k:float(np.std(x, axis=0).mean()*DB) for k, x in across.items()})
            print(layer.key, vowel, len(records), len(alternate), round(time.perf_counter()-t0, 1), flush=True)
    if len(records) != 495 or len(alternate) != 660:
        raise ValueError("Missing query")
    proof = dict(previous=sha256(a.previous), atlas=sha256(a.atlas), script=sha256(Path(__file__)),
                 estimator=sha256(Path(sc.__file__)), strength=a.regularization)
    return dict(proof=proof, choices=choices, baseline_checks=len(roundoff), max_difference_db=max(roundoff),
                matched=jb.summarize(records), cross=jb.summarize(alternate),
                source_std={k:float(np.mean([x[k] for x in source_std])) for k in source_std[0]},
                records=records, alternate=alternate, seconds=time.perf_counter()-t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tyc", "cv", "joint-model", "field", "timing", "tuner", "checkpoint", "code-model",
                 "upper-model", "atlas", "previous", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--regularization", type=float, default=.25)
    a = parser.parse_args()
    if (a.out.exists() or a.out.suffix.lower() != ".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc, a.cv))):
        parser.error("Supply a new report outside the input banks")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
