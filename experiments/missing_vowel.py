"""Can other vowels carry identity into an unseen vowel at a different pitch?

Rotate singers exactly as in timbre_match. Each evaluation singer supplies
four vowels from one register. No query spectrum or recording is used by the
predictor, even for the population means or the fitted scalar transfer strength.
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

from experiments.timbre_match import build, design, PANELS
from utvocal.provenance import sha256
from utvocal.timbre import centered, identity, transfer


def signatures(support, mean):
    # [singer, source register, omitted vowel, channel]. Indexing before
    # reduction ensures that the omitted measurement cannot influence G.
    rows = []
    for v in range(5):
        keep = np.arange(5)!=v
        observed = support[:,:,keep]
        proto = np.broadcast_to(mean[:,keep], observed.shape)
        rows.append(identity(observed,proto))
    return np.stack(rows, axis=2)


def coefficient(calibration):
    """One global slope. Leave each calibration singer out of both population means."""
    if len(calibration)<3:
        raise ValueError("Need at least three calibration singers")
    a, b = 0., 0.
    for i, ref in enumerate(calibration):
        mean = centered(np.delete(calibration,i,axis=0).mean(0))
        deviation = centered(ref)-mean
        g = signatures(ref[None],mean)[0]
        r, q = np.where(~np.eye(len(mean), dtype=bool))
        a += (g[r]*deviation[q]).sum()
        b += (g[r]**2).sum()
    return float(np.clip(a/max(b,1e-12),0,1))


def predict(support, calibration):
    slope = coefficient(calibration)
    mean = calibration.mean(0)
    # Output shape: [gallery singer, source bin, requested bin, vowel, channel].
    g = signatures(support,mean)[:,:,None]
    return slope, {k:transfer(mean[None,None], g, alpha) for k,alpha in [
        ("population",0.), ("half",.5), ("full",1.), ("fitted",slope)]}


def classify(x, y, *, axis):
    # Compare to actual recordings from the requested pitch. Only the evaluator sees these.
    # Put candidate items at -2 in both arrays. Never reward a tie.
    a,b = np.moveaxis(x,axis,-2),np.moveaxis(y,axis,-2)
    distances = abs(a[..., :,None,:]-b[...,None,:,:]).mean(-1)
    best = distances.argmin(-1)
    ties = (distances == distances.min(-1,keepdims=True)).sum(-1)>1
    hits = (best == np.arange(best.shape[-1])) & ~ties
    return np.moveaxis(hits,-1,axis)


def scores(pred, truth):
    a = centered(pred)
    q = np.broadcast_to(centered(truth)[:,None],a.shape)
    mae = abs(a-q).mean(-1)*(100/np.log(10))
    return dict(db=mae, voice=classify(a,q,axis=0), vowel=classify(a,q,axis=3))


def study(rows, panel):
    names, notes = design(panel)
    data, _, n = build(rows,names,notes)
    s,t = np.where(~np.eye(len(notes),dtype=bool))
    slopes = []
    totals = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for extra in combinations(range(1,7),3):
        gallery = [0,*extra]
        calibration = sorted(set(range(7))-set(gallery))
        slope, predicted = predict(data[0,gallery],data[0,calibration])
        slopes.append(slope)
        truth = data[1,gallery]
        baseline = scores(predicted["population"],truth)["db"]
        for key, result in predicted.items():
            values = scores(result,truth)
            values["better"] = values["db"] < baseline-1e-6
            for j, singer in enumerate(gallery):
                for item, array in values.items():
                    totals[key][names[singer]][item].append(float(array[j,s,t].mean()))
    summary = {}
    for key, records in totals.items():
        by_singer = {s:{k:float(np.mean(v)) for k,v in values.items()} for s,values in records.items()}
        macro = {k:float(np.mean([r[k] for r in by_singer.values()])) for k in by_singer[names[0]]}
        per_trial = {k:float(np.mean([x for v in records.values() for x in v[k]]))
                     for k in by_singer[names[0]]}
        summary[key] = dict(macro=macro,validation=by_singer[names[0]],by_singer=by_singer, per_trial=per_trial)
    return dict(singers=names, midi=notes, recordings=n, validation=names[0], alpha=slopes, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report")
    info = json.loads(args.input.read_text(encoding="utf8"))
    output = dict(input_sha256=sha256(args.input),credit=info["credit"],panels={})
    for name in PANELS:
        result = study(info["rows"],name)
        print(name, "alpha",np.round(np.percentile(result["alpha"],[0,50,100]),3))
        output["panels"][name] = result
        for k,r in result["summary"].items():
            print(k,{f:round(value,4) for f,value in r["macro"].items()})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
