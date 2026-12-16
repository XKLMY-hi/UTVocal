"""Hold out independent performances when pooling stable Japanese CV nuclei.

This is a local diagnostic on the same singer as paired_original, not a
generalization estimate, new model fit or automated choice of default.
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

from experiments import paired_original as po, paired_voice as pv, paired_vowel as iv
from utvocal import code_texture, voicebank
from utvocal.joint import energy, nuclei, profile, render, scaling, tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def gather(a,engine,estimator,deny):
    tyc = voicebank.scan(a.tyc)
    alt = voicebank.scan(a.cv)
    groups = {}
    sources = set()
    details = {}
    checks = {"all/balanced":a.balanced,"G4/both":a.pooled,"cv/syllables":a.other}
    for tag,bank,report,layers in [("all",a.tyc,tyc,pv.ORDINARY),("G4",a.tyc,tyc,("_G4",)),
                                    ("cv",a.cv,alt,("",))]:
        v,cv,counts = nuclei.collect(bank,report,layers)
        ids = {r.source for r in v+cv}
        if (len(ids)!=len(v)+len(cv) or ids & deny or tag=="G4" and not ids<=sources
                or tag=="cv" and ids & sources):
            raise ValueError("Unexpected source overlap")
        sources.update(ids)
        details[tag] = dict(isolated=len(v),cv=len(cv),counts=counts,sources=sorted(ids))
        field = engine.proof["field"]
        for mode in ("single",*nuclei.MODES) if tag!="cv" else ("single","syllables"):
            if mode=="single":
                value = estimator.choose(v,field)[0]
            else:
                value = nuclei.calibrate(estimator,field,v,cv,mode)
            name = tag+"/"+mode
            if name in checks:
                stored = profile.Profile.load(checks[name])
                if (value.field!=stored.field or value.coverage!=stored.coverage
                        or not np.array_equal(value.code,stored.code)):
                    raise ValueError("The command-line profile differs from the measured one")
            groups[name] = value.bank(engine)
    return groups,details


def inverse(rows,tables,engine,bank):
    candidates = [iv.candidates(row,tab,engine,bank,None)["control"] for row,tab in zip(rows,tables,strict=True)]
    gallery,active = (np.concatenate(x) for x in zip(*candidates,strict=True))
    y = np.vstack([t["truth"] for t in tables])
    labels = np.concatenate([t["labels"] for t in tables])
    picks,errors,margin = iv.inverse(y,gallery,active,labels)
    return dict(correct=int((picks==labels).sum()),db=float(errors.mean()),margin=float(margin.mean()),
                matrix=pv.jp.diag.compare_labels(labels,labels,picks)["matrix"])


def report(values,prior,real,labels,songs):
    masks = dict(all=np.ones(len(labels),bool),**{k:songs==k for k in pv.TAKES},
                 **{v:labels==j for j,v in enumerate(tr.VOWELS)})
    summary = {}
    for name,items in values.items():
        by_group = {}
        base = np.concatenate([x["db"] for x in values[name.split("/")[0]+"/single"]])
        error = np.concatenate([x["db"] for x in items])
        hit = np.concatenate([x["pred"] for x in items])==labels
        pitch = np.concatenate([x["cents"] for x in items])
        motion = np.concatenate([x["motion"] for x in items])
        for k,m in masks.items():
            by_group[k] = dict(total=int(m.sum()),db=float(error[m].mean()),hit=int(hit[m].sum()),
                               closer=int((error[m]<base[m]).sum()),pitch=int((pitch[m]<=50.).sum()),
                               motion=float(motion[m].mean()),difference=float(abs(real[m]-motion[m]).mean()))
        if name.endswith("/single"):
            code = dict(all="clock",G4="single",cv="other")[name.split("/")[0]]
            for k,row in by_group.items():
                expect = prior["summary"][code][k]
                if (abs(expect["db"]-row["db"])>.0005 or expect["across"]!=row["hit"]
                        or row["pitch"]!=expect["hit"] or abs(expect["motion"]-row["motion"])>.0005):
                    raise ValueError("Unable to reproduce isolated reference baseline")
        summary[name] = by_group
    return summary


def run(a):
    start = time.perf_counter()
    prior = json.loads(a.prior.read_text(encoding="utf8"))
    proof = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (prior["script"]!=sha256(Path(po.__file__)) or prior["device"]!=a.device
            or any(prior["proof"].get(k)!=v for k,v in proof.items() if k not in ("prior","other","balanced","pooled"))):
        raise ValueError("Use the same private material, device and models first")
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    voice = render.Engine(a.updated,a.field,a.updated_timing,a.tuner,correction="mean75",device=a.device)
    estimator = scaling.Estimator(voice.prior.projection.field,scaling.Atlas.load(a.atlas))
    groups,details = gather(a,voice,estimator,{r.source for r in rows})
    print("Checked profiles",round(time.perf_counter()-start,1),flush=True)
    codec = V2Codec(a.checkpoint,a.device)
    models = codec,code_texture.load(codec,"flow8",a.code_model),code_texture.Upper.load(codec,a.upper_model)
    energy.configure(codec,"limit")
    values = {key:[] for key in groups}
    for row,t in zip(rows,tables,strict=True):
        s,pitch,_ = po.transcribe(row.phones,t["script"],t["plan"])
        for name,bank in groups.items():
            y = po.related(voice,bank,s,pitch,models)
            info = po.measure(y[po.PAD*po.HOP:-po.PAD*po.HOP],t)
            values[name].append({k:info[k] for k in ("db","pred","cents","motion")})
        print(row.name,round(time.perf_counter()-start,1),flush=True)
    labels = np.concatenate([t["labels"] for t in tables])
    songs = np.concatenate([np.repeat(r.song,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    movement = np.concatenate([po.pa.motion(r.frames,t["windows"]) for r,t in zip(rows,tables,strict=True)])
    forward = report(values,prior,movement,labels,songs)
    reverse = {}
    for name,bank in groups.items():
        if name.startswith("all/"):
            reverse[name] = inverse(rows,tables,voice,bank)
            print("inverse",name,round(time.perf_counter()-start,1),flush=True)
    return dict(credit=pv.CREDIT,inputs=proof,script=sha256(Path(__file__)),device=a.device,reference=details,
                modules={m.__name__:sha256(Path(m.__file__)) for m in (pv,po,iv,nuclei,nuclei.cv_source,profile,scaling,render)},
                seconds=time.perf_counter()-start,summary=forward,inverse=reverse)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","field","tuner","checkpoint","updated","code-model","upper-model",
              "atlas","out","prior","updated-timing","balanced","pooled","other"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or any(a.out.resolve().is_relative_to(x.resolve())
            for x in (a.tyc,a.cv,a.archive.parent))):
        p.error("Write a new private JSON report outside the sources")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
