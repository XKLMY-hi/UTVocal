"""Check manual octave edits against real Japanese vowels sung at the destination.

Only a single source register is available. No destination query features
or performance controls enter the score. Compare edits and rewritten notes.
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

from experiments import carrier_split as split, scale_holdout as hold, score_energy as energy
from utvocal import resampling
from utvocal.joint import tract as tr
from utvocal.provenance import sha256


def pairs(notes):
    if len(set(notes)) != len(notes):
        raise ValueError("Duplicate notes")
    return [(i,j) for i,s in enumerate(notes) for j,t in enumerate(notes) if abs(t-s) == 12]


def voice_for(voice, estimator, refs, style, source, dest, hidden):
    if source == dest:
        raise ValueError("Need another recorded register")
    take = [r for (s,j,v), r in refs.items() if s == style and j == source and v != hidden]
    omit = {r.source for (s,j,v), r in refs.items() if s != style or j != source or v == hidden}
    want = [v for v in tr.VOWELS if v != hidden]
    if (sorted(r.vowel for r in take) != sorted(want) or len({r.source for r in take}) != len(take)
            or any(r.source in omit for r in take)):
        raise ValueError("Overlapping or incomplete reference material")
    private, decision = estimator.choose(take, voice.proof["field"])
    if hidden is not None and private.coverage[tr.VOWELS.index(hidden)]:
        raise ValueError("Used a missing vowel")
    item = copy(voice)
    item.bank = private.bank(voice)
    return item, bool(decision["scaled"])


def score_at(voice, vowel, note, dest):
    song = hold.Score((hold.Note(hold.KANA[vowel], note, 9600, 28800),), 38400)
    state = voice.preview(song)
    state["cents_from_A4"] = [float((note-69)*100)]*160
    orig = voice.prepare(song, state)
    result = hold.jb.edit(orig, (dest-note)*100)
    if result.plan.lead or np.any(result.plan.pitch != (dest-69)*100):
        raise ValueError("Bad output grid")
    return result, hold.jb.window(song)


def measure(dataset, refs, targets, notes, models, engines):
    voice, estimator, codec, texture, upper = models
    if refs.keys() != targets.keys() or len({r.source for r in refs.values()}) != len(refs):
        raise ValueError("Missing or repeated recordings")
    out = []
    for style in sorted({s for s,_,_ in refs}):
        table = {}
        for i,j in pairs(notes):
            for v in tr.VOWELS:
                for n,hidden in ((4,v),(5,None)):
                    key = (i,hidden)
                    if key not in table:
                        table[key] = voice_for(voice, estimator, refs, style, i, j, hidden)
                    model, scaled = table[key]
                    for mode,note in (("edit", notes[i]), ("write", notes[j])):
                        pred, ctx = score_at(model, v, note, notes[j])
                        data = dict(controls=hold.judge(hold.jb.controls(pred, ctx), targets, style, j, v))
                        for label, carrier in engines.items():
                            codec.model.carrier = carrier
                            response = hold.jb.response(codec, pred, ctx, texture, upper)
                            data[label] = hold.judge(response, targets, style, j, v)
                        out.append(dict(style=style, vowel=v, n=n, approach=mode, source=notes[i], dest=notes[j],
                                        scaled=scaled, scores=data))
            print(dataset, style, notes[i], notes[j], len(out), flush=True)
    return out


def run(a):
    tic = time.perf_counter()
    models = split.prepare(a)
    engines = energy.variants(models[2])
    pre = hold.pre
    wav = pre.lem.inputs(a.lem, all_refs=True, resampler=resampling.VERSION)
    refs, truth, _ = pre.crossed.extract(wav)
    if len(truth) != 105 or len(pairs(pre.lem.MIDI)) != 6:
        raise ValueError("Expected 105 LEM cells with three octave pairs")
    lem = measure("LEM", refs, truth, pre.lem.MIDI, models, engines)
    refs, truth, counts = pre.bank_panel(a.tyc, tuple(hold.jb.bt.GROUPS))
    if len(truth) != 20 or len(pairs(pre.TYC.values())) != 2:
        raise ValueError("Expected four ordinary layers")
    tyc = measure("TYC", refs, truth, tuple(pre.TYC.values()), models, engines)
    files = {k:sha256(x) for k,x in vars(a).items() if isinstance(x, Path) and x.is_file() and k != "lem"}
    code = {m.__name__:sha256(Path(m.__file__)) for m in
            (hold, pre, pre.crossed, pre.lem, split, split.sc, split.jb, split.render, energy, energy.energy)}
    return dict(device=a.device, script=sha256(Path(__file__)), inputs=files, code=code,
                lem=dict(credit="wik_wav, natural Japanese rows of LEM, CC BY 4.0", sha256=pre.lem.SHA, records=lem),
                tyc=dict(credit="つくよみちゃんUTAU音源（CV.夢前黎）, local evaluation", **counts, records=tyc),
                seconds=time.perf_counter()-tic)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tyc", "lem", "joint-model", "field", "timing", "tuner", "checkpoint",
                "code-model", "upper-model", "atlas", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or any(args.out.resolve().is_relative_to(root.resolve()) for root in (args.lem.parent, args.tyc))):
        p.error("Choose an unused path outside the source material")
    torch.set_num_threads(1)
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, ensure_ascii=False)
