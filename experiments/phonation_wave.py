"""Frozen controller checks against paired sustained sung vowels, on reanalyzed audio.

All neutral and flow sources are rendered before checking any counterpart.
Local, non-commercial numeric evaluation only. No mode fitting or export.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import extended_pitch as ep, phonation_pairs as pairs, recover_motion as trial
from utvocal import analysis_v2 as ac, expression as ex, performance as perf
from utvocal.joint import tract
from utvocal.provenance import sha256


vq = pairs.vq
ARMS = dict(base={},pressure={"pressure":1.},loose={"pressure":-1.},bright={"tension":1.},
            both={"pressure":1.,"tension":1.},air={"breath":1.},dry={"breath":-1.},
            airy_loose={"breath":1.,"pressure":-1.},dry_pressed={"breath":-1.,"pressure":1.})
BATCH = 16
SEED = 2917
METRICS = ("h1h2_db","brightness_db","offgrid_db","upper_db")


def gesture(p,settings):
    if not settings:
        return None
    values = p.new_zeros((*p.shape[:-1],len(ex.NAMES)))
    for name,x in settings.items():
        values[...,ex.NAMES.index(name)] = x
    # Sustained interior rather than an attack boost.
    return ex.Gesture(values,torch.zeros_like(values[...,:1]),tuple(k in settings for k in ex.NAMES),0)


@torch.inference_mode()
def render(controls,decoder):
    codec,texture,upper = decoder
    if codec.analysis!=ac.REFINED:
        raise ValueError("Use the refined V2.1 decoder")
    output = {k:[] for k in ARMS}
    for start in range(0,len(controls),BATCH):
        p = torch.as_tensor(controls[start:start+BATCH],device=codec.device)
        seed = SEED+start
        pitch = p[...,ac.PITCH:ac.PITCH+1]
        residual = perf.residual(codec,p,texture,seed)
        spec = upper.apply(codec,p,residual,pitch)
        saved = spec.clone()
        for name,settings in ARMS.items():
            y = codec.render(spec,p,pitch,None,None,seed,gesture=gesture(p,settings))
            out = y.cpu().numpy()
            if out.shape!=(len(p),vq.CLIP) or not np.isfinite(out).all() or not torch.equal(saved,spec):
                raise ValueError("Unexpected audio or mutation between conditions")
            output[name].extend(out)
    return {k:np.stack(v) for k,v in output.items()}


def vowels(keys,sources):
    # Same source mode, neighboring notes only. The comparison uses a
    # complete nine-class gallery and never the target note or target mode.
    lookup = {}
    for i,(midi,v,mode) in enumerate(keys):
        shapes = []
        for vowel in pairs.VOWELS:
            pool = [m.envelope for n in range(midi-2,midi+3) if n!=midi
                    and (m:=sources.get((n,vowel,mode))) is not None
                    and m.pitch is not None and abs(m.pitch-100.*(n-69))<=100.]
            if not pool:
                break
            shapes.append(np.mean(pool,axis=0))
        if len(shapes)==len(pairs.VOWELS):
            lookup[i] = pairs.VOWELS.index(v),np.stack(shapes)
    return lookup


def label(x,templates):
    if x.envelope is None:
        return 0
    k,table = templates
    e = abs(table-x.envelope).mean(1)
    return int(e[k]==e.min() and (e==e[k]).sum()==1)


def indices(keys,source,destination,real,measurements):
    matched = []
    for i,(note,v,mode) in enumerate(keys):
        if mode!=source:
            continue
        b = real.get((note,v,destination))
        if b is not None and pairs.stable(real[keys[i]],b,note):
            matched.append((i,b))
    stable = [(i,b) for i,b in matched if all(m[i].pitch is not None for m in measurements.values())]
    return matched,stable


def compare(keys,src,dst,real,measurements,lookup):
    matched,group = indices(keys,src,dst,real,measurements)
    if not group:
        raise ValueError("Missing matched stable performances")
    result = {}
    gallery = [i for i,_ in matched if i in lookup]
    for name,rows in measurements.items():
        stats = {}
        def summarize(gap,start,move):
            return dict(mae=float(np.mean(gap)),closer=int((np.asarray(gap)<start).sum()),
                        shift=float(np.median(move)))
        for k in METRICS:
            x,z,target = (np.array(arr) for arr in zip(*[
                (rows[i].values[k],measurements["base"][i].values[k],b.values[k]) for i,b in group]))
            stats[k] = summarize(abs(x-target),abs(z-target),x-z)
        x,z,target = (np.stack(arr)*tract.DB for arr in zip(*[
            (rows[i].envelope,measurements["base"][i].envelope,b.envelope) for i,b in group]))
        stats["spectrum"] = summarize(abs(x-target).mean(1),abs(z-target).mean(1),abs(x-z).mean(1))
        result[name] = dict(metrics=stats,stable=sum(rows[i].pitch is not None for i,b in matched),
                            vowel=sum(label(rows[i],lookup[i]) for i in gallery))
    return dict(n=len(matched),common=len(group),gallery=len(gallery),
                real_vowels=sum(label(real[keys[i]],lookup[i]) for i in gallery),systems=result)


def run(a):
    start = time.perf_counter()
    initial = json.loads(a.audit.read_text(encoding="utf8"))
    if initial["proof"]!=dict(source=pairs.HASH,script=sha256(Path(pairs.__file__)),meter=sha256(Path(vq.__file__))):
        raise ValueError("Use the frozen pairs and analysis")
    first = {key:clip for key,take,clip in pairs.excerpts(a.archive) if take==1}
    keys = sorted(k for k in first if k[2] in ("neutral","flow"))
    if Counter(k[2] for k in keys)!=dict(neutral=207,flow=128):
        raise ValueError("Incomplete rendering inputs")
    controls = np.stack([ac.analyze(first[k],version=ac.REFINED) for k in keys])
    outputs = render(controls,trial.models(a))
    truth = {k:vq.analyze(x) for k,x in first.items()}
    measurements,checks = {},{}
    ref = controls[:,31:33,ac.PITCH].mean(1,dtype=float)
    length = ep.SIZE
    begin = (vq.CLIP-length)//2
    for name,signals in outputs.items():
        measurements[name] = [vq.analyze(x) for x in signals]
        f0 = ep.analyze(signals[:,begin:begin+length])
        pitch = ep.compare(f0,440.*np.exp2(ref/1200.))["total"]
        checks[name] = dict(peak=float(abs(signals).max()),pitch=pitch,
                            stable=sum(x.pitch is not None for x in measurements[name]))
        print(name,pitch["hit"],pitch["consensus"],round(time.perf_counter()-start,1),flush=True)
    lookup = vowels(keys,truth)
    comparisons = {s+"_"+t:compare(keys,s,t,truth,measurements,lookup)
                   for s,t in [("neutral",k) for k in pairs.MODES[1:]]+[("flow","pressed")]}
    for k,v in comparisons.items():
        base = initial["flow_to_pressed"] if k=="flow_pressed" else initial["comparisons"][k.split("_")[1]]
        if v["n"]!=base["selected"]["n"]:
            raise ValueError("Changed pair counts")
    proof = dict(inputs={k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and k!="out"},
                 device=a.device,script=sha256(Path(__file__)),seed=SEED,batch=BATCH,
                 code={m.__name__:sha256(Path(m.__file__)) for m in (vq,pairs,trial,ep,tract,ac,ex,perf)})
    return dict(credit=pairs.CREDIT,proof=proof,arms=ARMS,checks=checks,
                comparisons=comparisons,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","audit","checkpoint","code-model","upper-model","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix!=".json" or a.out.resolve().is_relative_to(a.archive.resolve().parent)):
        p.error("Use a new JSON report outside the source directory")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
