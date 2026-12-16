"""Retest pooled references at +1200 cents with only held-out spectral templates."""
from copy import copy
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import nucleus_support as ns, pitch_gallery as pg
from utvocal.provenance import sha256


jb,tr = ns.jb,ns.tr


def galleries(layer,held):
    roles = tuple(jb.ROLES)
    if not set(held)<=set(roles) or len(set(held))!=len(held) or len(held)<2:
        raise ValueError("Need distinct held roles and independent comparisons")
    ix = [i for i,k in enumerate(roles) if k in held]
    targets = np.stack([[layer.targets[roles[i],v].envelope for v in tr.VOWELS] for i in ix])
    actual = tr.zero_gain(targets)
    disjoint = (actual.sum(0,keepdims=True)-actual)/(len(ix)-1)
    return ix,actual,disjoint


def analyze(case,layer,vowel,held,cache,previous):
    n = tr.VOWELS.index(vowel)
    ix,a,b = galleries(layer,held)
    result = []
    for mode,(control,wave,matrix) in cache.items():
        x,active,_,_ = control
        y,valid,f0,_ = wave
        m = matrix[ix]
        projected = pg.clip_low(x[ix],m)
        metrics = {}
        for label,source in (("same",a),("others",b)):
            shifted = np.einsum("tij,tkj->tki",m,source)
            metrics[label+"/old"] = pg.compare(y[ix],valid[ix],source,n)
            metrics[label+"/new"] = pg.compare(y[ix],valid[ix],shifted,n)
            metrics[label+"/ideal"] = pg.compare(projected,active[ix],shifted,n)
            metrics[label+"/source"] = pg.compare(x[ix],active[ix],source,n)
        actual = pg.clip_low(a[:,n],m)
        metrics["others/recorded"] = pg.compare(actual,np.full(len(ix),True),np.einsum("tij,tkj->tki",m,b),n)
        for pos,i in enumerate(ix):
            role = tuple(jb.ROLES)[i]
            original = previous[layer.key,vowel,role,case][mode+"/1200"]
            fixed = metrics["same/old"][pos]
            if (fixed["nearest"]!=original["prediction"] or abs(fixed["db"]-original["db"])>.0005
                    or round(float(f0[i])*8)!=original["hits"]):
                raise ValueError("High F0 waveform did not reproduce")
            result.append(dict(layer=layer.key,vowel=vowel,role=role,available=case,mode=mode,shift=1200,
                               n=mode+str(5 if case else 4),hits=original["hits"],
                               residual_db=float(abs(y[i]-projected[pos]).mean()*tr.DB),
                               scores={k:v[pos] for k,v in metrics.items()}))
    return result


def run(a):
    tic = time.perf_counter()
    old = json.loads(a.previous.read_text(encoding="utf8"))
    proof = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (old["script"]!=sha256(Path(ns.__file__)) or old["device"]!=a.device or not old["audio"]
            or any(old["inputs"].get(k)!=v for k,v in proof.items() if k!="previous")):
        raise ValueError("Require the previous full waveform experiment")
    previous = {(r["layer"],r["vowel"],r["role"],r["available"]):r["scores"] for r in old["cases"]}
    voice,estimator,codec,texture,upper = ns.split.prepare(a)
    ns.energy.configure(codec,"limit")
    groups = jb.collect(a.tyc,a.cv)
    rows = []
    for layer in groups.values():
        banks = {(fold,masked):ns.panel(layer,fold,masked,voice,estimator)
                 for fold in ns.PANELS for masked in (None,*tr.VOWELS)}
        for v in tr.VOWELS:
            score = jb.request(layer.midi,v)
            ctx,state = jb.window(score),voice.preview(score)
            for missing in (None,v):
                cache = {}
                for fold in ns.PANELS:
                    held,choices = banks[fold,missing]
                    for mode in ("single","balanced"):
                        if mode=="single" and mode in cache:
                            continue
                        engine = copy(voice)
                        engine.bank = choices[mode].bank(engine)
                        p = jb.edit(engine.prepare(score,state),1200)
                        cache[mode] = jb.controls(p,ctx),jb.response(codec,p,ctx,texture,upper),pg.matrix(p.plan,ctx)
                    rows.extend(analyze(missing is None,layer,v,held,cache,previous))
        print(layer.key,len(rows),round(time.perf_counter()-tic,1),flush=True)
    if len(previous)!=990 or len(rows)!=1980:
        raise ValueError("Expected two waveforms for each of 990 cases")
    return dict(inputs=proof,device=a.device,seconds=time.perf_counter()-tic,script=sha256(Path(__file__)),
                code={m.__name__:sha256(Path(m.__file__)) for m in (ns,pg,jb,ns.energy,tr)},
                summary=pg.summarize(rows),cases=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tyc","cv","timing","tuner","joint-model","field","checkpoint","code-model","upper-model",
              "atlas","previous","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    ns.split.save(p.parse_args(),run,p)
