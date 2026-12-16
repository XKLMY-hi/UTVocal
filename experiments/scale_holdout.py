"""Drop whole registers from a bank before averaging or calibrating any vowel.

Compare the compact joint profile to the earlier interpolating warp in a
shared renderer. Fixed written pitches and full 48 kHz synthesis, without
the target register. Labels, other registers and styles are scored separately.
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

from experiments import joint_bank as jb, register_holdout_score as pre
from utvocal import code_texture, performance as pf, resampling
from utvocal.japanese import KANA
from utvocal.joint import profile, render, scaling as sc
from utvocal.joint.tract import DB, VOWELS
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score


def support(refs, style, target, hidden):
    source = [item for (s, j, v), item in refs.items() if s == style and j != target and v != hidden]
    excluded = {r.source for (s, j, v), r in refs.items() if s != style or j == target or v == hidden}
    if (not source or len(source) != len({x.source for x in source})
            or any(r.source in excluded or r.vowel == hidden for r in source)):
        raise ValueError("Missing sources, or a hidden condition reached calibration")
    return source


def judge(reply, truth, style, i, v):
    x, ok, pitch, octaves = reply
    choices = [truth[style, i, m] for m in VOWELS]
    styles = sorted({k[0] for k in truth})
    label = jb.classify(x[0], ok[0], choices)
    result = dict(db=float(abs(x[0]-truth[style, i, v]).mean()*DB), active=bool(ok[0]),
                  vowel=label == VOWELS.index(v), prediction=VOWELS[label] if label >= 0 else "_")
    if len(styles) > 1:
        other = [truth[s, i, v] for s in styles]
        result["style"] = jb.classify(x[0], ok[0], other) == styles.index(style)
    if pitch is not None:
        result.update(hits=round(8*float(pitch[0])), octaves=round(8*float(octaves[0])))
    return result


def cases(voice, old, score, layers, refs, style, target, notes, label, estimator):
    origins = tuple(i for i in range(len(notes)) if i != target)
    midi = notes[target]
    worker = copy(voice)
    base = pre.crossed.probe(old, label, midi)
    state = voice.preview(score)
    state["cents_from_A4"] = base.plan.pitch.tolist()
    choices, value = {}, {}
    for n, hidden in ((4, label), (5, None)):
        table = pre.split(layers, style, target, hidden, origins)
        value[f"linear.{n}"] = table.apply(old, base, score)
        train = support(refs, style, target, hidden)
        if len(train) != len(origins)*n:
            raise ValueError("Invalid reference count")
        sha = voice.proof["field"]
        plain = profile.Profile.fit(estimator.field, sha, train)
        scaled = estimator.fit(train, sha)
        selected, decision = estimator.choose(train, sha)
        choices[str(n)] = decision
        for name, item in (("original", plain), ("scaled", scaled)):
            worker.bank = item.bank(voice)
            for amount in ("75", "100"):
                worker.anchor = "mean"+amount
                p = worker.prepare(score, state)
                tag = f"{name}{amount}.{n}"
                value[tag] = p
                if decision["scaled"] == (name == "scaled"):
                    if not np.array_equal(item.code, selected.code):
                        raise ValueError("Different selected profile")
                    value[f"selected{amount}.{n}"] = p
    if len(value) != 14 or any(p.plan.lead or not np.array_equal(base.plan.pitch, p.plan.pitch)
                               for p in value.values()):
        raise ValueError("Mismatched timeline")
    return choices, value


def study(voice, old, decoder, estimator, refs, truth, notes):
    if refs.keys() != truth.keys() or len({r.source for r in refs.values()}) != len(refs):
        raise ValueError("Expect distinct support cells")
    rows = []
    for style in sorted({k[0] for k in truth}):
        for i, midi in enumerate(notes):
            for vowel in VOWELS:
                score = Score((Note(KANA[vowel], midi, 9600, 28800),), 38400)
                ctx = jb.window(score)
                choices, items = cases(voice, old, score, decoder.layers, refs, style, i, notes, vowel, estimator)
                scores, cache = {}, {}
                for k, p in items.items():
                    if id(p) not in cache:
                        raw = jb.controls(p, ctx)
                        pcm = jb.response(decoder.codec, p, ctx, decoder.texture, decoder.upper)
                        cache[id(p)] = dict(controls=judge(raw, truth, style, i, vowel),
                                            wave=judge(pcm, truth, style, i, vowel))
                    scores[k] = cache[id(p)]
                rows.append(dict(style=style, midi=midi, vowel=vowel, choices=choices, scores=scores,
                                 edge=i in (0, len(notes)-1)))
            print(style, midi, len(rows), flush=True)
    groups = defaultdict(list)
    for r in rows:
        for name in ("all", "edges" if r["edge"] else "inside", r["vowel"], "style"+str(r["style"])):
            groups[name].append(r)
    summary = {name:{k:{variant:jb.report([row["scores"][k][variant] for row in sample])
                     for variant in ("controls", "wave")} for k in rows[0]["scores"]} for name, sample in groups.items()}
    return dict(summary=summary, records=rows)


def run(a):
    from types import SimpleNamespace
    tic = time.perf_counter()
    voice = render.Engine(a.joint_model, a.field, a.timing, a.tuner, device=a.device)
    old = pf.PairedVoice(a.frame, a.temporal, a.timing, a.tuner, a.device)
    atlas = sc.Atlas.load(a.atlas)
    if atlas.proof != dict(sources=list(old.models), timing=sha256(a.timing), tuner=sha256(a.tuner)):
        raise ValueError("Inconsistent model and atlas")
    codec = V2Codec(a.checkpoint, a.device)
    decoder = SimpleNamespace(codec=codec, texture=code_texture.load(codec, "flow8", a.code_model),
                              upper=code_texture.Upper.load(codec, a.upper_model))
    estimator = sc.Estimator(voice.prior.projection.field, atlas, regularization=a.regularization)
    doc = dict(inputs={k:sha256(v) for k, v in vars(a).items() if isinstance(v, Path) and v.is_file() and k != "lem"},
               code={m.__name__:sha256(Path(m.__file__)) for m in (jb, pre, pre.crossed, pre.lem, profile, sc, render)},
               script=sha256(Path(__file__)), device=a.device, regularization=a.regularization)
    if a.lem:
        wav = pre.lem.inputs(a.lem, all_refs=True, resampler=resampling.VERSION)
        refs, truth, _ = pre.crossed.extract(wav)
        if len(truth) != 105:
            raise ValueError("Expected 105 LEM targets")
        decoder.layers = pre.fit_layers(old, refs)
        doc["lem"] = dict(credit="wik_wav, LEM natural Japanese rows, CC BY 4.0", source=pre.lem.SHA,
                          **study(voice, old, decoder, estimator, refs, truth, pre.lem.MIDI))
    if a.tyc:
        refs, truth, counts = pre.bank_panel(a.tyc, tuple(jb.bt.GROUPS))
        decoder.layers = pre.fit_layers(old, refs)
        doc["tyc"] = dict(credit="つくよみちゃんUTAU音源（CV.夢前黎）, local evaluation", **counts,
                          **study(voice, old, decoder, estimator, refs, truth, tuple(pre.TYC.values())))
    doc["seconds"] = time.perf_counter()-tic
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "temporal", "joint-model", "field", "timing", "tuner", "checkpoint",
                 "code-model", "upper-model", "atlas", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--tyc", type=Path)
    parser.add_argument("--lem", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--regularization", type=float, default=.25)
    args = parser.parse_args()
    if (not (args.lem or args.tyc) or args.out.exists() or args.out.suffix.lower() != ".json" or any(
            p and args.out.resolve().is_relative_to(p.resolve()) for p in (args.tyc, args.lem and args.lem.parent))):
        parser.error("Supply at least one panel and a fresh report outside the source directories")
    torch.set_num_threads(1)
    results = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False, ensure_ascii=False)
    print(results["seconds"])
