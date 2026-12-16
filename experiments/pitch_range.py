"""Verify high and low octave readings in previously completed numerical runs."""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import extended_pitch as meter, paired_variation as pair, recover_motion as rec
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.dsp import HOP
from utvocal.joint import render, scaling
from utvocal.provenance import sha256


def readings(windows,cents,prior):
    d = meter.compare(meter.analyze(windows),440.*np.exp2(cents.astype(float)/1200.))
    first = d["total"]
    if (first["n"],first["hit"][0],first["octave"][0],first["available"][0])!=prior:
        raise ValueError("Historical pitch counts failed to reproduce")
    return d


@torch.inference_mode()
def codec_study(a):
    before = json.loads(a.report.read_text(encoding="utf8"))
    proof = before["proof"]
    if (before["split"]!="test" or proof["script"]!=sha256(Path(rec.__file__))
            or a.device!=proof["device"]
            or any(v!=sha256(getattr(a,k)) for k,v in proof["inputs"].items())
            or any(v!=sha256(a.data/k/"index.json") for k,v in proof["cache"].items())):
        raise ValueError("Reproduce the decoder test at this revision")
    codec,texture,upper = rec.models(a)
    result = {}
    for group,records in before["reports"].items():
        clips = rec.gather(list(rec.cache.read(a.data/group,group,"test")))
        output = {k:[] for k in records}
        for i in range(0,len(clips.x),rec.BATCH):
            p = torch.as_tensor(clips.x[i:i+rec.BATCH],device=codec.device)
            base = p[...,ac.PITCH:ac.PITCH+1]
            residual = perf.residual(codec,p,texture,seed=421+i)
            for shift in (-1200,0,1200):
                f0 = base+shift
                spec = upper.apply(codec,p,residual,f0)
                for name in ("base",before["chosen"]):
                    q = rec.deblur.correct(p,*rec.MODELS[name])
                    wav = codec.render(spec,q,f0,None,None,seed=421+i)
                    mid = rec.MID*HOP
                    output[f"{name}/{shift}"].append(wav[:,mid-meter.SIZE//2:mid+meter.SIZE//2].cpu().numpy())
        for arm,audio in output.items():
            target = (clips.x[...,ac.PITCH]+int(arm.split("/")[1]))[:,rec.MID-1:rec.MID+1].mean(1)
            old = records[arm]["pitch"]
            comparison = readings(np.vstack(audio),target,tuple(old[k] for k in ("total","correct","octave","measured")))
            result[f"{group}/{arm}"] = comparison
            print(group,arm,comparison["total"],flush=True)
    return result


def paired_study(a):
    before = json.loads(a.report.read_text(encoding="utf8"))
    proof = before["proof"]
    if (proof["script"]!=sha256(Path(pair.__file__)) or proof["device"]!=a.device
            or any(v!=sha256(getattr(a,k)) for k,v in proof["inputs"].items())):
        raise ValueError("Use corresponding paired-variation settings")
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,correction="mean75",device=a.device)
    rows = pair.pv.read(a.archive)
    tabs = pair.pv.analyze(rows)
    banks,_ = pair.pv.profiles(voice,scaling.Atlas.load(a.atlas),pair.pv.references(a.tyc,a.cv),{r.source for r in rows})
    voice.bank = banks["all"]
    arms = pair.ts.verified(a)
    codec,texture,upper = rec.models(a)
    shifts = (0,1200,-1200)
    systems = {(k,s):[] for k in arms if not k.startswith("white/") for s in shifts}
    targets = []
    seed = proof["seeds"][0]
    for i,(row,tab) in enumerate(zip(rows,tabs,strict=True)):
        pred,script = pair.predict(voice,row,tab)
        centers = np.array([(a+b)*HOP//2 for _,a,b in tab["windows"]])
        targets.append(np.interp(centers/HOP-.5,np.arange(len(tab["plan"].pitch)),tab["plan"].pitch))
        take = centers[:,None]+np.arange(-meter.SIZE//2,meter.SIZE//2)+pair.po.PAD*HOP
        for (k,s),samples in systems.items():
            model,gain = arms[k]
            updated = pair.ts.locked(pred,script,model,gain,seed+1009*i)
            if s:
                updated = updated.with_pitch(updated.plan.pitch+s)
            y = perf.synthesize(codec,updated,kind=texture,upper=upper,seed=seed)
            samples.append(y[take])
        print(i+1,flush=True)
    report = {}
    for (k,s),samples in systems.items():
        key = f"{k}/{s}"
        prior = before["summary"][key]["all"]
        expected = prior["n"],prior["pitch"][0],prior["octave"][0],prior["n"]-prior["missing"][0]
        report[key] = readings(np.vstack(samples),np.concatenate(targets)+s,expected)
        print(key,report[key]["total"],flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="study",required=True)
    for name in ("codec","paired"):
        p = sub.add_parser(name)
        keys = ("checkpoint","code-model","upper-model","report","data","out")
        if name=="paired":
            keys += ("joint-model","field","timing","tuner","intonation","archive","atlas",
                     "tyc","cv","original","model","valid")
        for key in keys:
            p.add_argument("--"+key,type=Path,required=True)
        p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = parser.parse_args()
    roots = [a.data]+([a.tyc,a.cv,a.archive.parent] if a.study=="paired" else [])
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in roots)):
        parser.error("Use a new JSON file outside the input sources")
    start = time.perf_counter()
    torch.set_num_threads(1)
    result = paired_study(a) if a.study=="paired" else codec_study(a)
    doc = dict(script=sha256(Path(__file__)),previous=sha256(a.report),meter=sha256(Path(meter.__file__)),
               seconds=time.perf_counter()-start,device=a.device,summary=result)
    if a.study=="paired":
        doc["credit"] = pair.pv.CREDIT
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False)
