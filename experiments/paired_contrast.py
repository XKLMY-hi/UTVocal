"""Separate shared spectral color, vowel-specific contrasts and pitch bias.

Use two naturally sung excerpts by the UTAU source. The 152-window clock,
full predicted controls and reference selection are locked to paired_voice.
No recordings, logits or spectral parameters are exported or fitted.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import paired_voice as pv
from utvocal.joint import render, scaling, tract as tr
from utvocal.provenance import sha256


def decomposition(code):
    x = tr.validate(code,(tr.K,tr.N))
    shared = np.broadcast_to(x.mean(0),x.shape)
    residual = x-shared
    return dict(full=x,shared=shared,residual=residual,
                rotate=shared+np.roll(residual,1,axis=0),invert=shared-residual)


def conditions(p,estimator,groups,digest):
    """Each condition receives exactly the same true register and pitch."""
    complete = sum((groups[k] for k in pv.ORDINARY),())
    calibration,_ = estimator.choose(complete,digest)
    other,_ = estimator.choose(groups["CV"],digest)
    out = {"population":p.bank(),"other":p.bank(other.code)}
    for prefix,bank in (("",calibration),("other/",other)):
        for name,code in decomposition(bank.code).items():
            if prefix and name=="full":
                continue
            out[prefix+name] = p.bank(code)
    for v in tr.VOWELS:
        masked,_ = estimator.choose([r for r in complete if r.vowel != v],digest)
        if masked.coverage[tr.VOWELS.index(v)]:
            raise ValueError("Incorrect reference exclusion")
        out["missing/"+v] = p.bank(masked.code)
    return out


def contrasts(y,v,n,song):
    """Spectral differences of real vowel pairs in one take and exactly one register."""
    i,j = np.triu_indices(len(v),k=1)
    keep = (v[i]!=v[j]) & (n[i]==n[j]) & (song[i]==song[j])
    i,j = i[keep],j[keep]
    if len(i) == 0:
        raise ValueError("No common-register pairs")
    return i,j,y[i]-y[j]


def rates(labels,pred):
    return dict(correct=int((labels==pred).sum()),
                balanced=float(np.mean([(pred[labels==k]==k).mean() for k in np.unique(labels)])))


def metrics(y,truth,active,labels,midi,song,templates):
    direct = pv.jp.diag.retrieve(y,active,templates)
    # Remove global level (already centered) and any affine dB tilt over log Hz.
    axis = tr.zero_gain(np.log(tr.FREQ))
    err = (y-truth)*tr.DB
    adjusted = err-np.outer(err@axis,axis)/(axis@axis)
    i,j,real = contrasts(truth,labels,midi,song)
    pred = y[i]-y[j]
    distance = np.mean(abs(real-pred),axis=1)*tr.DB
    keys = np.minimum(labels[i],labels[j])*tr.K+np.maximum(labels[i],labels[j])
    relation = np.einsum("ij,ij->i",real,pred)
    norm = np.linalg.norm(real,axis=1)*np.linalg.norm(pred,axis=1)
    return dict(db=float(abs(err).mean()),tilt_free=float(abs(adjusted).mean()),
                pairs=len(i),kinds=len(np.unique(keys)),contrast_db=float(distance.mean()),
                macro_contrast_db=float(np.mean([distance[keys==k].mean() for k in np.unique(keys)])),
                alignment=float((relation/np.maximum(norm,1.e-9)).mean()),
                other_performance=rates(labels,direct))


def local_gallery(y,labels,midi,song):
    """Same performance, same register with neighbors; exclude the full query clip.

    Prefer same register. A missing vowel makes the gallery unavailable.
    Return a separate mask so incomplete templates are never counted as misses.
    """
    names = np.array([a.rstrip("1234567890") for a in song])
    out = np.zeros((len(y),tr.K,tr.N))
    complete = np.ones(len(y),bool)
    for key in np.unique(song):
        pick = song == key
        for j in range(tr.K):
            choose = ~pick & (names == names[pick][0]) & (labels == j)
            if not choose.any():
                complete[pick] = False
                continue
            weights = np.exp(-.5*((midi[pick,None]-midi[choose][None])/2.)**2)+.003
            out[pick,j] = (weights@y[choose])/weights.sum(1,keepdims=True)
    return out,complete


def diagnostic(rows,tables,voice,banks,prior):
    v = np.concatenate([t["labels"] for t in tables])
    actual = np.vstack([t["truth"] for t in tables])
    n = np.concatenate([t["midi"] for t in tables])
    takes = np.concatenate([np.repeat(r.name,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    other = np.vstack([t["templates"] for t in tables])
    local,complete = local_gallery(actual,v,n,takes)
    # The two gallery experiments may have distinct, explicitly named denominators.
    def measure(y,active):
        report = metrics(y,actual,active,v,n,takes,other)
        if complete.any():
            predicted = pv.jp.diag.retrieve(y[complete],active[complete],local[complete])
            report["same_performance"] = dict(total=int(complete.sum()),**rates(v[complete],predicted))
        else:
            report["same_performance"] = dict(total=0)
        return report
    result = dict(recorded=measure(actual,np.ones(len(v),bool)))
    missing = np.zeros_like(actual)
    usable = np.zeros(len(v),bool)
    saved = np.zeros(len(v),bool)
    for name,bank in banks.items():
        curves = [pv.prediction(voice,t["script"],t["plan"],bank,.75).controls for t in tables]
        records = [pv.jp.diag.features(x,t["windows"]) for x,t in zip(curves,tables,strict=True)]
        y = np.vstack([x for x,_ in records])
        ok = np.concatenate([u for _,u in records])
        if name.startswith("missing/"):
            keep = v==tr.VOWELS.index(name.split("/")[1])
            missing[keep],usable[keep],saved[keep] = y[keep],ok[keep],True
            continue
        result[name] = measure(y,ok)
    if not saved.all():
        raise ValueError("Partial masked test")
    result["missing"] = measure(missing,usable)
    for name,k in (("full","all"),("other","CV"),("population","population")):
        control = prior["summary"]["both"]["control/"+k]
        current = result[name]
        if (len(v) != control["total"] or abs(current["db"]-control["db"]) > .0005
                or current["other_performance"]["correct"] != control["correct"]):
            raise ValueError("Study did not reproduce original score")
    return result


def run(a):
    prior = json.loads(a.previous.read_text(encoding="utf8"))
    proof = prior["proof"]
    inputs = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (proof["script"] != sha256(Path(pv.__file__)) or a.device != prior["device"]
            or any(proof["inputs"].get(k) != val for k,val in inputs.items() if k != "previous")):
        raise ValueError("Use matching models, archive and prior measurement")
    rows = pv.read(a.archive)
    groups = pv.references(a.tyc,a.cv)
    for k,refs in groups.items():
        if prior["reference"][k]["sources"] != [r.source for r in refs]:
            raise ValueError("Reference changed")
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,device=a.device)
    proj = voice.prior.projection
    calibration = scaling.Estimator(proj.field,scaling.Atlas.load(a.atlas))
    banks = conditions(proj,calibration,groups,voice.proof["field"])
    results = diagnostic(rows,pv.analyze(rows),voice,banks,prior)
    return dict(script=sha256(Path(__file__)),inputs=inputs,device=a.device,credit=pv.CREDIT,results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","joint-model","field","timing","tuner","atlas","previous","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower() != ".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc,a.cv,a.archive.parent))):
        p.error("Choose a new report outside all sources")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
