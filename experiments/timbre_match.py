"""Use pitch-matched arpeggios as references, retrieve singers from independent scales.

Each four-person comparison includes one validation singer and three of the
remaining six. The other three training singers alone supply any pitch/vowel
means. All observations and all singers are fixed before computing distances.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.timbre_panel import VOWELS, TASKS
from utvocal.pretrain.corpus import SINGERS, TEST, VALID, source_role
from utvocal.provenance import sha256


# Maximal contiguous regions with both exercises and five vowels in each cell.
# The two male panels partially overlap. Report them separately, never pool them.
PANELS = {"female":("female",range(60,73,3), set()),
          "lower":("male",range(48,61,3),{"male9"}),
          "upper":("male",range(60,67,3),{"male8"})}


def design(name):
    group, notes, exclude = PANELS[name]
    eligible = {s for s in SINGERS-TEST-exclude if s.startswith(group)}
    return sorted(eligible, key=lambda s:(s not in VALID,s)), list(notes)


def build(rows, singers, notes):
    cells = defaultdict(list)
    sources = {}
    for r in rows:
        s, anchor = r["singer"], r["anchor"]
        if s not in singers or anchor not in notes:
            continue
        if s in TEST or r["split"]!=source_role("vocalset/"+s):
            raise ValueError("Wrong source role")
        entry = r["task"], s, r["vowel"], r["style"]
        if sources.setdefault(r["source"],entry) != entry:
            raise ValueError("One recording appeared in multiple conditions")
        key = (TASKS.index(r["task"]), singers.index(s), notes.index(anchor), VOWELS.index(r["vowel"]))
        cells[key].append(r)
    shape = (2,len(singers),len(notes),5)
    envelope = np.zeros((*shape,32))
    pitch = np.zeros((*shape,1))
    for key in np.ndindex(shape):
        members = cells[key]
        if not members or len(members)!=len(set(r["source"] for r in members)):
            raise ValueError("Missing cell or duplicate vote")
        envelope[key] = np.mean([r["envelope"] for r in members], 0)
        pitch[key] = np.mean([r["pitch"]-100*(r["anchor"]-69) for r in members])
    return envelope, pitch, len(sources)


def features(envelope, pitch, gallery, calibrators):
    if (set(gallery) & set(calibrators) or len(calibrators)<1 or 0 in calibrators):
        raise ValueError("Calibration singers must be distinct and exclude validation")
    out = {"pitch_offset":pitch[:,gallery]}
    for name, band in [("full",slice(None)),("middle",slice(3,27))]:
        x = envelope[...,band]
        x = x-x.mean(-1, keepdims=True)
        # Statistics from reference exercise only, no query scales or gallery recordings.
        mean = x[0,calibrators].mean(0)
        diff = x[:,gallery]-mean
        out[name] = x[:,gallery]
        out[name+"_adjusted"] = diff
        out[name+"_direction"] = diff/np.maximum(1e-8, np.linalg.norm(diff,axis=-1,keepdims=True))
    return out


def trial(x):
    """Hits indexed by [source pitch, query pitch, singer, query vowel]."""
    ref, query = x
    other = (ref.sum(2,keepdims=True)-ref)/4.
    pooled = (ref.mean(2,keepdims=True),query.mean(2,keepdims=True))
    for mode, (a,b) in {"same_vowel":(ref,query),"held_vowel":(other,query),"five_vowels":pooled}.items():
        # [candidate singer, reference bin, query singer, query bin, vowel, component]
        dist = abs(a[:,:,None,None]-b[None,None]).mean(-1)
        pred = dist.argmin(0)
        ties = (dist==dist.min(0, keepdims=True)).sum(0)>1
        hits = ((pred == np.arange(len(a))[None,:,None,None]) & ~ties)
        yield mode, hits.transpose(0,2,1,3), ties.transpose(0,2,1,3)


def evaluate(rows, name):
    singers, notes = design(name)
    if len(singers)!=7 or singers[0] not in VALID or set(singers[1:]) & VALID:
        raise ValueError("Unexpected validation allocation")
    envelope, pitch, n = build(rows, singers, notes)
    delta = abs(np.subtract.outer(notes,notes))
    masks = {"same":delta==0,"cross":delta>0,"extremes":delta==delta.max()}
    values = defaultdict(lambda:defaultdict(lambda:np.zeros(3, dtype=int)))
    for extra in combinations(range(1,7),3):
        gallery = [0,*extra]
        calibrators = sorted(set(range(7))-set(gallery))
        for method,x in features(envelope,pitch,gallery,calibrators).items():
            for task, hits, ties in trial(x):
                for label, mask in masks.items():
                    h,t = hits[mask], ties[mask]
                    for i, k in enumerate(gallery):
                        values[label,task,method][singers[k]] += [h[:,i].sum(),h[:,i].size,t[:,i].sum()]
    result = {k:defaultdict(dict) for k in masks}
    for (label,task,method), info in values.items():
        rate = {k:float(a[0]/a[1]) for k,a in info.items()}
        result[label][task][method] = dict(
            macro=float(np.mean(list(rate.values()))), validation=rate[singers[0]],
            by_singer={k:dict(correct=int(h),total=int(n),ties=int(t)) for k,(h,n,t) in info.items()})
    return dict(singers=singers, midi=notes, validation=singers[0], recordings=n, summary=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report")
    info = json.loads(args.input.read_text(encoding="utf8"))
    report = dict(input_sha256=sha256(args.input), credit=info["credit"], panels={})
    for k in PANELS:
        out = evaluate(info["rows"], k)
        report["panels"][k] = out
        print(k, out["singers"], out["recordings"], "recordings")
        for mode, entries in out["summary"]["cross"].items():
            print(mode, {a:round(s["macro"],3) for a,s in entries.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
