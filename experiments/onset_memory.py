"""Hold out each complete vowel column of an UTAU consonant memory.

The five *standalone* vowels remain the same in every arm. An optional
attack memory visits only the other four columns of the CV grid, without
any target token or OTO time entering generation. Quantify band differences
and a held classifier as well as vowel and pitch retention in decoded PCM.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import carrier_split as split, initial_context as ic, initial_probe as ip
from experiments import initial_reference as ir, joint_bank as jb, onset_retrieval as sr
from utvocal import analysis_v2 as ac, japanese, performance as perf
from utvocal.dsp import HOP
from utvocal.joint import energy, onsets as mem
from utvocal.provenance import sha256
from utvocal.voicebank import scan


def measurements(a,key,layer,engine,proof):
    root = a.cv if key=="CV" else a.tyc
    entries = {}
    for row,e,path,pre in ir.query(root,engine,key,layer.midi):
        index = row["role"],row["vowel"]
        source = row["source"]
        if (source!=layer.targets[index].source or any(proof[source][k]!=row[k] for k in row)
                or source in {r.source for r in layer.references}):
            raise ValueError("Mismatched or overlapping CV")
        kana = ip.KANA[ip.ROWS.index(index[0])][ip.VOWELS.index(index[1])]
        phone,vowel = japanese.phones(kana)
        if vowel!=index[1] or ip.ROWS[ip.CANONICAL[phone,vowel]]!=index[0]:
            raise ValueError("Inconsistent kana")
        y,t = ic.entry(path,e)
        code = mem.measure(y,t)
        if t!=pre or code is None:
            raise ValueError("Invalid support or timeline")
        entries[index] = (row,ir.waveform(y,t),(phone,vowel,source,code))
    if len(entries)!=55:
        raise ValueError("Incomplete attack panel")
    return entries


def support(entries,hidden):
    inputs = [v[2] for v in sr.exclude(entries,hidden).values()]
    hold = {r[0]["source"] for k,r in entries.items() if k[1]==hidden}
    if (len(inputs)!=44 or len(hold)!=11 or any(x[1]==hidden or x[2] in hold for x in inputs)):
        raise ValueError("Leaked CV")
    result = mem.Memory.build(inputs)
    if any(hidden in r.evidence for r in result.rows):
        raise ValueError("Hidden vowel reached the estimator")
    return result


def shuffled(memory):
    """Derange supported row names only, keeping unsupported exact phones absent."""
    live = [r for r in memory.rows if r.initial in tuple(ip.ROWS)]
    if len(live)!=sr.COUNT:
        raise ValueError("Unexpected supported consonants")
    return mem.Memory(tuple(replace(r,initial=s.initial)
                            for r,s in zip(live,live[1:]+live[:1],strict=True)))


def checks(base,prediction):
    if prediction.plan is not base.plan or not np.array_equal(prediction.nuclei,base.nuclei):
        raise ValueError("Shifted timing or pitch")
    c = base.plan.consonant
    keep = np.arange(ac.CHANNELS)!=ac.ONSET
    if not np.array_equal(base.controls[~c][:,keep],prediction.controls[~c][:,keep]):
        raise ValueError("Memory changed non-onset frames")
    if not np.array_equal(prediction.controls[:,ac.PITCH],np.where(
            prediction.controls[:,ac.ACTIVE]>.5,base.plan.pitch,0.)):
        raise ValueError("Unexpected F0 source")
    diff = np.any(prediction.controls[:,keep]!=base.controls[:,keep],1)
    return np.bincount(base.plan.index[diff],minlength=len(base.nuclei))>0


def candidates(base,local,other):
    return {"base":base,"level":local.apply(base,.8,"level"),"spectrum":local.apply(base,.8,"spectrum"),
            "moderate":local.apply(base,.4),"local":local.apply(base,.8),
            "swapped":other.apply(base,.8),"wrong":shuffled(local).apply(base,.8)}


def judge(meter,x,goal):
    q = meter.classify(ip.features(x)).argmax(1)
    return dict(prediction=q.tolist(),distances=sr.encode(sr.compare(x,goal)))


def pcm(models,pred,ctx,layer,groups,vowel,recorded,meter,shift):
    _,_,codec,texture,upper = models
    item = jb.edit(pred,shift)
    audio = perf.synthesize(codec,item,kind=texture,upper=upper)
    if len(audio)!=item.plan.samples or item.plan.lead or not np.isfinite(audio).all():
        raise ValueError("Invalid rendered signal")
    clips = np.stack([ir.waveform(audio,n) for n in item.nuclei])
    crops = audio.reshape(-1,HOP)[ctx].reshape(len(ctx),-1)
    data = jb.wave.analyze(crops,item.plan.pitch[ctx])
    values = jb.judge(data,layer,groups,vowel)
    report = judge(meter,clips,recorded)
    report.update(vowels=values,peak=float(np.max(abs(audio))))
    return report


def summarize(cases):
    out = {}
    for key in cases[0]["results"]:
        stats = [c["results"][key] for c in cases]
        results = sr.summary([t["distances"] for t in stats])
        correct = np.stack([t["prediction"] for t in stats])==np.arange(sr.COUNT)
        results.update(correct=int(correct.sum()),by_class=correct.sum(0).tolist())
        if "vowels" in stats[0]:
            results["vowel"] = jb.report([r for t in stats for r in t["vowels"]])
            results["peak"] = max(t["peak"] for t in stats)
        out[key] = results
    return out


def setup(a):
    previous = json.loads(a.previous.read_text(encoding="utf8"))
    files = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (any(files[k]!=v for k,v in previous["proof"]["inputs"].items())
            or len(previous["cases"])!=990 or not files["reference"]):
        raise ValueError("Use the fixed clockB baseline on the same models and files")
    by_cv = {(r["layer"],r["role"],r["vowel"]):r for r in previous["cases"] if r["n"]==5}
    proof = sr.read_sources(a)
    if len(by_cv)!=495 or {v["source"] for v in by_cv.values()}!=set(proof):
        raise ValueError("Mismatched CV keys")
    models = split.prepare(a)
    energy.configure(models[2],"limit")
    groups = jb.collect(a.tyc,a.cv)
    styles = {k:l for k,l in groups.items() if l.midi==67}
    meter = ip.Probe.read(a.probe,a.device)
    engines = {root:SimpleNamespace(report=scan(root)) for root in (a.tyc,a.cv)}
    entries = {k:measurements(a,k,g,engines[a.cv if k=="CV" else a.tyc],proof) for k,g in groups.items()}
    return models,groups,styles,meter,entries,by_cv,files


def run(a):
    start = time.perf_counter()
    models,groups,styles,meter,entries,by_cv,files = setup(a)
    voice,estimate = models[:2]
    print("ready",round(time.perf_counter()-start,1),flush=True)
    cases = []
    for layer in groups.values():
        key = layer.key
        other = entries["_G4" if key=="CV" else "CV"]
        profile,_ = estimate.choose(layer.references,voice.proof["field"])
        voice.bank = profile.bank(voice)
        for v in ip.VOWELS:
            local,rival = support(entries[key],v),support(other,v)
            score = jb.request(layer.midi,v)
            automatic = voice.prepare(score)
            ctx = jb.window(score)
            recorded = sr.matrix(entries[key],v)
            outputs = {}
            for treatment,pred in candidates(automatic,local,rival).items():
                hit = checks(automatic,pred)
                mask = [japanese.phones(k[ip.VOWELS.index(v)])[0] in tuple(ip.ROWS) for k in ip.KANA]
                if not np.array_equal(hit,np.asarray(mask)&(treatment!="base")):
                    raise ValueError("Missed or extra intervention")
                clip = ip.cut(pred.controls,pred.nuclei)
                result = judge(meter,clip,recorded)
                outputs[treatment+"/control"] = result
                if treatment=="base":
                    original = [by_cv[key,k,v]["pred"]["control"] for k in ip.ROWS]
                    new = [ip.ROWS[i] for i in result["prediction"]]
                    if original!=new:
                        raise ValueError("Changed baseline acoustic controls")
                if a.audio:
                    for shift in jb.SHIFTS if treatment in ("local","base","swapped") else (0,):
                        outputs[treatment+"/"+str(shift)] = pcm(models,pred,ctx,layer,styles,v,recorded,meter,shift)
            cases.append(dict(layer=key,vowel=v,eligible=mask,results=outputs))
        print(key,len(cases),round(time.perf_counter()-start,1),flush=True)
    if len(cases)!=45 or sum(sum(r["eligible"]) for r in cases)!=450:
        raise ValueError("Incomplete initial comparison")
    return dict(script=sha256(Path(__file__)),inputs=files,device=a.device,pcm=a.audio,summary=summarize(cases),
                helpers={m.__name__:sha256(Path(m.__file__)) for m in (mem,sr,ip,ir,jb,split,energy,perf)},
                cases=cases,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tyc","cv","probe","joint-model","field","timing","tuner","checkpoint","reference",
              "code-model","upper-model","atlas","previous","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--audio",action="store_true")
    split.save(p.parse_args(),run,p)
