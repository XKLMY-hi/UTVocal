"""Fixed transcriptions, fixed pitch, four draws and a one-octave intervention.

Private, local numerical tests on an independent matched recording. Neither
the performance nor the UTAU voicebank is used for training or selection.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import held_variation as held, paired_original as po, trajectory_score as ts
from utvocal import performance as perf, score_commands
from utvocal.dsp import HOP
from utvocal.joint import phrasing, render, scaling
from utvocal.provenance import sha256


pv = po.pv
SHIFTS = (0,-1200,1200)


def predict(voice,row,table):
    score,pitch,_ = po.transcribe(row.phones,table["script"],table["plan"])
    state = dict(voice.preview(score),cents_from_A4=pitch.tolist())
    pred = voice.prepare(score,state)
    notes,marks,lead,key,curve = score_commands.landmarks(voice,score,state)
    if (lead or pred.plan.lead or pred.score_sha256!=key or not np.array_equal(pred.plan.pitch,pitch)
            or not np.array_equal(curve,pitch)):
        raise ValueError("Different edited pitch or clock")
    script = phrasing.timeline(notes,marks,score.samples,render.lengths(notes,state),lead=lead)
    return pred,script


def measure(voice,decoder,systems,row,table,offset):
    pred,script = predict(voice,row,table)
    codec,texture,upper = decoder
    trim = po.PAD*HOP
    for arm,(model,gain) in systems.items():
        group = defaultdict(list)
        for seed in held.SEEDS:
            key = seed+1009*offset
            base = ts.locked(pred,script,model,gain,key)
            for shift in (SHIFTS if not arm.startswith("white/") else (0,)):
                updated = base.with_pitch(base.plan.pitch+shift) if shift else base
                if shift:
                    edited = ts.locked(pred.with_pitch(pred.plan.pitch+shift),script,model,gain,key)
                    if not np.array_equal(edited.controls,updated.controls):
                        raise ValueError("Pitch and envelope intervention do not commute")
                wave = perf.synthesize(codec,updated,kind=texture,upper=upper,seed=seed)
                tab = dict(table,plan=replace(table["plan"],pitch=table["plan"].pitch+shift))
                group[shift].append(po.measure(wave[trim:-trim],tab))
        for shift,draws in group.items():
            windows = table["windows"]
            metrics = ts.cells(np.stack([d["frames"] for d in draws]),row.frames,windows)
            for i,(m,(v,_,_)) in enumerate(zip(metrics,windows,strict=True)):
                yield arm,shift,dict(**m,letter=pv.tr.VOWELS[v],song=row.song,
                                     pitch=[bool(r["cents"][i]<=50.) for r in draws],
                                     missing=[bool(not np.isfinite(r["cents"][i])) for r in draws],
                                     octave=[bool(abs(r["cents"][i]-1200.)<=50.) for r in draws],
                                     hits=[bool(r["pred"][i]==v) for r in draws],
                                     rejected=[bool(not r["ok"][i]) for r in draws],
                                     db0=float(draws[0]["db"][i]),motion0=float(draws[0]["motion"][i]))


def summary(values):
    keys = ("hits","rejected","pitch","octave","missing")
    records = {}
    for group in ("all",*pv.TAKES,*pv.tr.VOWELS):
        select = [r for r in values if group in ("all",r["letter"],r["song"])]
        stats = ts.mean([{k:value for k,value in r.items() if k not in (*keys,"letter","song")} for r in select])
        counts = {key:np.sum([r[key] for r in select],axis=0).tolist() for key in keys}
        records[group] = dict(n=len(select),scores=stats,**counts)
    return records


def run(a):
    start = time.perf_counter()
    inputs = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    previous = json.loads(a.original.read_text(encoding="utf8"))
    names = dict(joint_model="updated",timing="updated_timing")
    if (previous["script"]!=sha256(Path(po.__file__)) or previous["device"]!=a.device
            or any(previous["proof"][names.get(k,k)]!=v for k,v in inputs.items()
                   if k not in ("original","intonation","model","valid"))
            or previous["helpers"][pv.__name__]!=sha256(Path(pv.__file__))):
        raise ValueError("Use matching original settings")
    systems = ts.verified(a)
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,correction="mean75",device=a.device)
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    banks,_ = pv.profiles(voice,scaling.Atlas.load(a.atlas),pv.references(a.tyc,a.cv),{r.source for r in rows})
    voice.bank = banks["all"]
    decoder = ts.vs.trial.models(a)
    values = defaultdict(list)
    for i,(row,tab) in enumerate(zip(rows,tables,strict=True)):
        for arm,shift,result in measure(voice,decoder,systems,row,tab,i):
            values[arm,shift].append(result)
        print(i+1,round(time.perf_counter()-start,1),flush=True)
    reports = {f"{arm}/{shift}":summary(group) for (arm,shift),group in values.items()}
    expected = previous["summary"]["clock"]["all"]
    test = reports["base/0"]["all"]
    if (any(v["all"]["n"]!=152 for v in reports.values()) or test["pitch"][0]!=expected["hit"]
            or test["hits"][0]!=expected["across"] or abs(test["scores"]["db0"]-expected["db"])>.0005
            or abs(test["scores"]["motion0"]-expected["motion"])>.0005):
        raise ValueError("Failed to reproduce transcription reference")
    proof = dict(inputs=inputs,script=sha256(Path(__file__)),seeds=list(held.SEEDS),device=a.device,
                 code={m.__name__:sha256(Path(m.__file__)) for m in
                       (held,ts,ts.vs,ts.vs.var,pv,po,phrasing,render,perf,score_commands,scaling)})
    return dict(proof=proof,seconds=time.perf_counter()-start,summary=reports,credit=pv.CREDIT)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("joint-model","field","timing","tuner","intonation","checkpoint","code-model","upper-model",
              "tyc","cv","archive","atlas","original","model","data","valid","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc,a.cv,a.data,a.archive.parent))):
        p.error("Use a new numeric report outside the sources")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False)
