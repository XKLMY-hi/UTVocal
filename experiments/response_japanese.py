"""Audit the optional register response with disjoint Japanese UTAU and LEM notes."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import personal_octave as po, register_response as study
from utvocal import resampling
from utvocal.joint import energy, register_response as rr, tract as tr
from utvocal.provenance import sha256


def selected(path,field):
    data = json.loads(path.read_text(encoding="utf8"))
    proof = data["proof"]
    options = {str(k):np.mean([data["summary"][str(k)+"/"+n]["mean"] for n in "45"])
               for k in study.STRENGTHS}
    if (data["format"]!=study.FORMAT or data["split"]!="valid" or proof["field"]!=sha256(field)
            or proof["script"]!=sha256(Path(study.__file__)) or proof["code"][rr.__name__]!=sha256(Path(rr.__file__))
            or str(data["precision"])!=min(options,key=options.get)):
        raise ValueError("Use a matching frozen register benchmark")
    return data["precision"]


def evaluate(models,profile,note,v,styles,style,j,truth):
    voice,_,codec,texture,upper = models
    out = {}
    for mode,private in (("static",profile.profile),("response",profile)):
        actor = copy(voice)
        actor.bank = private.bank(actor)
        prediction,ctx = po.score_at(actor,v,note,note)
        if not np.array_equal(prediction.plan.pitch,np.full_like(prediction.plan.pitch,(note-69)*100)):
            raise ValueError("Changed target F0")
        controls = po.hold.jb.controls(prediction,ctx)
        audio = po.hold.jb.response(codec,prediction,ctx,texture,upper)
        for arm,arr in (("controls",controls),("pcm",audio)):
            stats = po.hold.judge(arr,truth,style,j,v)
            if ("style" in stats)!=(len(styles)>1):
                raise ValueError("Mismatched speaker settings")
            out[mode+"/"+arm] = stats
    return out


def panel(models,refs,truth,notes,precision):
    voice,estimator = models[:2]
    if refs.keys()!=truth.keys() or len({r.source for r in refs.values()})!=len(refs):
        raise ValueError("Use distinct complete references")
    records = []
    styles = sorted({s for s,_,_ in refs})
    for style in styles:
        for j,note in enumerate(notes):
            for hidden in (None,*tr.VOWELS):
                support = po.hold.support(refs,style,j,hidden)
                size = 5-int(hidden is not None)
                if len(support)!=size*(len(notes)-1):
                    raise ValueError("Missing evidence for a training register")
                private,decision = rr.calibrate(estimator,support,voice.proof["field"],precision,transfer=True)
                for v in (hidden,) if hidden else tr.VOWELS:
                    result = evaluate(models,private,note,v,styles,style,j,truth)
                    records.append(dict(n=size,vowel=v,style=style,note=note,
                                        edge=j in (0,len(notes)-1),scaled=decision["scaled"],results=result))
        print(style,len(records),flush=True)
    return records


def run(a):
    start = time.perf_counter()
    precision = selected(a.valid,a.field)
    models = po.split.prepare(a)
    energy.configure(models[2],"limit")
    pre = po.hold.pre
    audio = pre.lem.inputs(a.lem,all_refs=True,resampler=resampling.VERSION)
    refs,truth,_ = pre.crossed.extract(audio)
    if len(truth)!=105:
        raise ValueError("Need three LEM settings and seven registers")
    lem = panel(models,refs,truth,pre.lem.MIDI,precision)
    refs,truth,counts = pre.bank_panel(a.tyc,tuple(po.hold.jb.bt.GROUPS))
    if len(truth)!=20 or counts["queries"]!=220:
        raise ValueError("Need four ordinary TYC layers and 220 independent CVs")
    tyc = panel(models,refs,truth,tuple(pre.TYC.values()),precision)
    paths = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file() and k!="lem"}
    return dict(precision=precision,device=a.device,inputs=paths,script=sha256(Path(__file__)),
                code={m.__name__:sha256(Path(m.__file__)) for m in (po,po.hold,pre,rr,energy,study)},
                lem=dict(credit="LEM natural Japanese recordings by wik_wav, CC BY 4.0",
                         sha256=pre.lem.SHA,records=lem),
                tyc=dict(credit="つくよみちゃんUTAU音源（CV.夢前黎）, local evaluation",**counts,records=tyc),
                seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tyc","lem","joint-model","field","timing","tuner","checkpoint","code-model","upper-model",
              "atlas","valid","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(b.resolve()) for b in (a.lem.parent,a.tyc))):
        p.error("Use a new report outside the input data")
    torch.set_num_threads(1)
    report=run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False,ensure_ascii=False)
