"""Compare bank register strategies against the same paired Japanese performances.

The test fixes the supplied phone times and observed pitch. Each candidate
only changes the timbre profile. No song-specific correction is estimated.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import paired_vowel as inv, paired_voice as pv, response_japanese as jp
from utvocal.joint import acoustics as ja, register_response as rr, render, scaling, tract as tr
from utvocal.provenance import sha256


def interpolated(banks,groups,standard,method):
    """Use one bank per reference pitch, and select by written note only."""
    order = sorted(groups,key=lambda k:np.median([r.midi for r in groups[k]]))
    pitch = np.array([np.median([r.midi for r in groups[k]]) for k in order])
    if len(pitch)<2 or np.any(np.diff(pitch)<=0):
        raise ValueError("Need distinct layers")
    grid = np.arange(128)
    if method=="linear":
        weight = tr.weights(pitch,grid)
    elif method=="smooth":
        z = -.5*((grid[:,None]-pitch[None])/4.)**2
        weight = np.exp(z-z.max(1,keepdims=True))
        weight /= weight.sum(axis=1,keepdims=True)
    else:
        raise ValueError("Unknown register selection")
    def combine(k):
        x = np.stack([getattr(banks[s],k) for s in order])
        return np.einsum("ts,stij->tij",weight,x).astype(np.float32)
    return ja.Bank(combine("vowels"),combine("delta"),standard.global_shape.copy())


def score(rows,tables,voice,bank,models):
    parts = [inv.candidates(r,t,voice,bank,models) for r,t in zip(rows,tables,strict=True)]
    actual = np.vstack([t["truth"] for t in tables])
    v = np.concatenate([t["labels"] for t in tables])
    n = np.concatenate([t["midi"] for t in tables])
    other = np.vstack([t["templates"] for t in tables])
    system = {}
    for name in parts[0]:
        y,valid = [np.concatenate(x) for x in zip(*(b[name] for b in parts),strict=True)]
        truth = np.arange(len(v)),v
        direct = pv.jp.diag.retrieve(y[truth],valid[truth],other)
        choose,err,margin = inv.inverse(actual,y,valid,v)
        masks = dict(all=np.ones(len(v),bool),lower=n<=65,upper=n>65,
                     **{x:v==i for i,x in enumerate(tr.VOWELS)})
        stats = {}
        for k,pick in masks.items():
            diag = pv.jp.diag.compare_labels(v[pick],v[pick],choose[pick])
            stats[k] = dict(total=int(pick.sum()),correct=diag["correct"],
                            forward=int((direct[pick]==v[pick]).sum()),
                            margin=float(margin[pick].mean()),db=float(err[pick].mean()),
                            confusion=diag["matrix"])
        system[name] = stats
    return system


def run(a):
    start = time.perf_counter()
    old = json.loads(a.inverse.read_text(encoding="utf8"))
    prior = json.loads(a.previous.read_text(encoding="utf8"))
    proof = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (old["arm"]!="all" or old["inputs"]["previous"]!=proof["previous"]
            or old["script"]!=sha256(Path(inv.__file__)) or old["device"]!=a.device
            or any(proof[k]!=v for k,v in old["inputs"].items())):
        raise ValueError("Use the same prior, inverse baseline, sources, device and acoustic models")
    precision = jp.selected(a.valid,a.field)
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,device=a.device)
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    atlas = scaling.Atlas.load(a.atlas)
    groups = pv.references(a.tyc,a.cv)
    banks,choices = pv.profiles(voice,atlas,groups,[r.source for r in rows])
    if choices!=prior["reference"]:
        raise ValueError("Reference mismatch")
    ordinary = {k:groups[k] for k in pv.ORDINARY}
    refs = sum(ordinary.values(),())
    estimate = scaling.Estimator(voice.prior.projection.field,atlas)
    private,_ = rr.calibrate(estimate,refs,voice.proof["field"],precision,transfer=True)
    if not np.array_equal(private.profile.bank(voice).vowels,banks["all"].vowels):
        raise ValueError("Changed static representation")
    arms = dict(static=banks["all"],response=private.bank(voice))
    for key in ("linear","smooth"):
        arms[key] = interpolated(banks,ordinary,banks["all"],key)
    decoder = None
    if "pcm" in old["results"]:
        codec = inv.V2Codec(a.checkpoint,a.device)
        texture = inv.code_texture.load(codec,"flow8",a.code_model)
        upper = inv.code_texture.Upper.load(codec,a.upper_model)
        inv.energy.configure(codec,"limit")
        decoder = codec,texture,upper
    records = {}
    for name,model in arms.items():
        records[name] = stats = score(rows,tables,voice,model,decoder)
        if name=="static":
            for domain,values in stats.items():
                src = old["results"][domain]["both"]
                q = values["all"]
                if (q["correct"]!=src["inverse"] or q["forward"]!=src["across"]
                        or abs(q["db"]-src["db"])>.0005 or abs(q["margin"]-src["margin"])>.0005):
                    raise ValueError("Different inverse baseline")
        print(name,round(time.perf_counter()-start,1),flush=True)
    return dict(credit=pv.CREDIT,device=a.device,proof=proof,precision=precision,results=records,
                script=sha256(Path(__file__)),seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","joint-model","field","timing","tuner","atlas","previous","out",
              "checkpoint","code-model","upper-model","valid","inverse"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc,a.cv,a.archive.parent))):
        p.error("Choose a new report outside all sources")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
