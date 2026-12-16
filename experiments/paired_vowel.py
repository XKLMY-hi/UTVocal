"""Reverse the paired UTAU vowel test to remove the real-template shortage.

The query is a held real vowel. Generate five synthetic candidates by
intervening on only that phone; timing, F0 and the speaker stay fixed.
All competitors are evaluated on exactly the same real waveform segment.
This test is deliberately supplied the performance clock and pitch.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import paired_voice as pv, paired_contrast as contrast, phrase_audio as pa
from utvocal import analysis_v2 as ac, code_texture, performance as perf
from utvocal.dsp import HOP
from utvocal.joint import energy, render, scaling, sequence as seq, tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def registers(row,script):
    edges = np.array([0]+[p.stop for p in row.phones])
    centers = (np.arange(len(script.midi))+.5)*HOP
    i,j = np.searchsorted(centers,edges[:-1]),np.searchsorted(centers,edges[1:])
    j[-1] = len(centers)
    if (j<=i).any():
        raise ValueError("Cannot infer registers of sub-frame phones from the aligned clock")
    midi = script.midi[i].copy()
    check = seq.encode(row.phones,midi,len(centers))
    if any(not np.array_equal(x,y) for x,y in zip((script.midi,script.features,script.tokens),
                                                  (check.midi,check.features,check.tokens),strict=True)):
        raise ValueError("A phone was not represented by a unique rounded register")
    return midi


def intervene(row,script,midi,window,vowel):
    truth,a,b = window
    if not (0 <= a < b <= len(script.state) and 0 <= vowel < tr.K
            and (script.state[a:b]==seq.FIRST+truth).all()):
        raise ValueError("The window must be inside the stated vowel")
    start,stop = (a+.5)*HOP,(b-.5)*HOP
    phones = list(row.phones)
    i, = [i for i,p in enumerate(phones) if p.start<=start<=stop<p.stop]
    if phones[i].symbol != tr.VOWELS[truth]:
        raise ValueError("Incompatible phone clock")
    phones[i] = replace(phones[i],symbol=tr.VOWELS[vowel])
    other = seq.encode(phones,midi,len(script.state))
    if (not np.array_equal(script.midi,other.midi) or not np.array_equal(script.on,other.on)
            or not (other.state[a:b]==seq.FIRST+vowel).all()):
        raise ValueError("An intervention changed the register or another event")
    return other


def inverse(y,templates,active,labels):
    if (templates.shape != (len(y),tr.K,tr.N) or active.shape != templates.shape[:2]
            or labels.shape != (len(y),) or not np.isfinite(y).all() or not np.isfinite(templates).all()):
        raise ValueError("Use one bank of five candidates per real vowel")
    d = abs(y[:,None]-templates).mean(-1)*tr.DB
    # A nonperiodic competing candidate must never grant a free win.
    pick = pv.jp.diag.retrieve(y,active.all(1),templates)
    own = d[np.arange(len(d)),labels]
    margin = np.where(np.arange(tr.K)==labels[:,None],np.inf,d).min(1)-own
    return pick,own,margin


def decode(z,windows,models):
    x = {"control":pv.jp.diag.features(z.controls,windows)}
    if models is not None:
        codec,texture,upper = models
        y = perf.synthesize(codec,z,kind=texture,upper=upper)
        take,local = pa.indices(windows,len(z.controls))
        x["pcm"] = pv.jp.diag.features(pa.analyze(y,take),local)
    return x


def candidates(row,tab,voice,bank,models):
    script,plan = tab["script"],tab["plan"]
    midi = registers(row,script)
    windows = tab["windows"]
    count = len(windows)
    actual = pv.prediction(voice,script,plan,bank,.75)
    all_true = decode(actual,windows,models)
    slots = {key:(np.zeros((count,tr.K,tr.N)),np.zeros((count,tr.K),bool)) for key in all_true}
    for i,window in enumerate(windows):
        truth = window[0]
        for v in range(tr.K):
            if v == truth:
                y = {name:(e[i:i+1],ok[i:i+1]) for name,(e,ok) in all_true.items()}
            else:
                other = intervene(row,script,midi,window,v)
                pred = pv.prediction(voice,other,plan,bank,.75)
                if not np.array_equal(pred.plan.pitch,actual.plan.pitch):
                    raise ValueError("Changed pitch in the competing waveform")
                y = decode(pred,[window],models)
            for key,(env,valid) in y.items():
                slots[key][0][i,v] = env[0]
                slots[key][1][i,v] = valid[0]
    return slots


def group(rows,tables,by_case,reference,key):
    labels = np.concatenate([t["labels"] for t in tables])
    real = np.vstack([t["truth"] for t in tables])
    song = np.concatenate([np.repeat(r.song,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    clip = np.concatenate([np.repeat(r.name,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    midi = np.concatenate([t["midi"] for t in tables])
    other = np.vstack([t["templates"] for t in tables])
    local,complete = contrast.local_gallery(real,labels,midi,clip)
    masks = {"both":np.ones(len(labels),bool),**{k:song==k for k in pv.TAKES},
             **{v:labels==i for i,v in enumerate(tr.VOWELS)}}
    result = {}
    for kind in by_case[0]:
        gallery,active = [np.concatenate(xs) for xs in zip(*(r[kind] for r in by_case),strict=True)]
        idx = np.arange(len(labels)),labels
        generated = gallery[idx]
        match = active[idx]
        picks,actual,margin = inverse(real,gallery,active,labels)
        direct = pv.jp.diag.retrieve(generated,match,other)
        old = reference["summary"]["both"][kind+"/"+key]
        if abs(actual.mean()-old["db"]) > .0005 or int((direct==labels).sum()) != old["correct"]:
            raise ValueError("True candidate did not reproduce the frozen run")
        alternatives = dict(inverse=picks,across=direct,local=pv.jp.diag.retrieve(generated,match,local),
                            real_across=pv.jp.diag.retrieve(real,np.ones(len(labels),bool),other),
                            real_local=pv.jp.diag.retrieve(real,np.ones(len(labels),bool),local))
        report = {}
        for name,select in masks.items():
            targets = labels[select]
            out = dict(total=int(select.sum()),local_n=int((select&complete).sum()),
                       margin=float(margin[select].mean()),db=float(actual[select].mean()),
                       rejected=int((picks[select]==tr.K).sum()))
            for k,v in alternatives.items():
                use = select&complete if k.endswith("local") else select
                out[k] = int((labels[use]==v[use]).sum())
            out["inverse_matrix"] = pv.jp.diag.compare_labels(targets,targets,picks[select])["matrix"]
            report[name] = out
        result[kind] = report
    return result


def run(a):
    tic = time.perf_counter()
    prior = json.loads(a.previous.read_text(encoding="utf8"))
    inputs = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (prior["proof"]["script"] != sha256(Path(pv.__file__))
            or any(prior["proof"]["inputs"].get(k)!=v for k,v in inputs.items() if k!="previous")):
        raise ValueError("Run on the same held TYC material, bank and models")
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,device=a.device)
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    banks,choices = pv.profiles(voice,scaling.Atlas.load(a.atlas),pv.references(a.tyc,a.cv),[r.source for r in rows])
    if choices != prior["reference"]:
        raise ValueError("Reference choice changed")
    decoder = None
    if not a.controls:
        codec = V2Codec(a.checkpoint,a.device)
        texture = code_texture.load(codec,"flow8",a.code_model)
        upper = code_texture.Upper.load(codec,a.upper_model)
        energy.configure(codec,"limit")
        decoder = codec,texture,upper
    arm = a.arm
    parts = []
    for r,t in zip(rows,tables,strict=True):
        parts.append(candidates(r,t,voice,banks[arm],decoder))
        print(r.name,len(t["windows"]),round(time.perf_counter()-tic,1),flush=True)
    report = group(rows,tables,parts,prior,arm)
    return dict(arm=arm,results=report,device=a.device,inputs=inputs,seconds=time.perf_counter()-tic,
                script=sha256(Path(__file__)),code={m.__name__:sha256(Path(m.__file__)) for m in
                (pv,pa,contrast,seq,ac,perf,energy)},credit=pv.CREDIT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","joint-model","field","timing","tuner","atlas","previous","out",
              "checkpoint","code-model","upper-model"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("all","population","CV",*pv.ORDINARY),default="all")
    p.add_argument("--controls",action="store_true")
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
