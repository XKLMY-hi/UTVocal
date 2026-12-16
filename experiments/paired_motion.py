"""Distinguish damped acoustic control changes from F0 grid and decoding effects.

Local repeat of the private paired study. Transcription, target measurements
and diagnostic resynthesis use the real utterance only for evaluation.
"""
import argparse
from collections import defaultdict
from copy import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import paired_voice as pv, paired_original as po, short_motion as sm
from utvocal import analysis_v2 as ac, code_texture, performance as perf, phrase
from utvocal.dsp import HOP
from utvocal.joint import energy, render, scaling
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def waveform(z,row):
    wav = z.read("Normal/"+row.name+".wav")
    raw = pv.rd.decode(wav,44100,"PCM_16")
    if hashlib.sha256(wav).hexdigest()!=row.source or hashlib.sha256(raw).hexdigest()!=row.pcm:
        raise ValueError("Performance source changed")
    audio = pv.resampling.to_48k(raw,44100)
    y = np.asarray(audio*min(10.,.80/float(abs(audio).max())),np.float32)
    return np.pad(y,(0,-len(y)%(4*HOP)))


def constant(pred,phones):
    """Remove within-nucleus variation of acoustic controls while retaining the exact supplied F0."""
    p = pred.controls.copy()
    centers = (np.arange(len(p))+.5)*HOP
    for phone in phones:
        if phone.symbol not in tuple(pv.tr.VOWELS):
            continue
        start,end = np.searchsorted(centers,[phone.start,phone.stop])
        if end>start:
            p[start:end] = p[start:end].mean(0)
    p[:,ac.PITCH] = pred.controls[:,ac.PITCH]
    p[:,ac.ACTIVE] = pred.controls[:,ac.ACTIVE]
    p[:,ac.STRENGTH] = np.minimum(p[:,ac.STRENGTH],p[:,ac.ACTIVE])
    return replace(pred,controls=p)


def diagnostics(row,tab,y,voice,bank,raw,models):
    """Full real controls are upper-bound diagnostics, never used by score synthesis."""
    packed = raw.encode(y)
    if not np.array_equal(packed.frames,row.frames):
        raise ValueError("Different source controls")
    yield "real",y,row.frames
    yield "codec",raw.decode(packed),None
    script,plan = tab["script"],tab["plan"]
    labels = pv.prediction(voice,script,plan,bank,.75)
    real = replace(labels,controls=row.frames.copy()).with_pitch(plan.pitch)
    frozen = constant(real,row.phones)
    if not np.array_equal(frozen.plan.pitch,labels.plan.pitch):
        raise ValueError("The locked pitch changed")
    flat = np.asarray((script.midi.astype(float)-69.)*100.,np.float32)
    yield "predicted_control",None,labels.controls
    for k,x in (("real_control",real),("steady_control",frozen),("predicted",labels)):
        yield k,po.decode(x,models),None
        yield k+"_flat",po.decode(x.with_pitch(flat),models),None


def perform(a,row,tab,voice,bank,renderer,models,deny,expected):
    s,pitch,stat = po.transcribe(row.phones,tab["script"],tab["plan"])
    trim = po.PAD*HOP
    p = renderer.prepare(s,flat=True)
    classic,_,counts = po.original(a.tyc,p,pitch,a.engine.resolve(),a.wavtool.resolve(),deny)
    if dict(**stat,**counts)!=expected:
        raise ValueError("Different original UTAU material")
    yield "original",classic[trim:-trim],None
    yield "unit",renderer.render(p,pitch)[trim:-trim],None
    actor = copy(voice)
    actor.bank = bank
    state = dict(actor.preview(s),cents_from_A4=pitch.tolist())
    pred = actor.prepare(s,state)
    if pred.plan.lead or not np.array_equal(pred.plan.pitch,pitch):
        raise ValueError("Prediction clocks differ")
    yield "clock_control",None,pred.controls[po.PAD:-po.PAD]
    yield "clock",po.decode(pred,models)[trim:-trim],None


def record(entry,row,tab,stores):
    name,signal,frames = entry
    if frames is None:
        frames = ac.analyze(signal,version=ac.REFINED)
    if frames.shape!=row.frames.shape:
        raise ValueError("Mismatched utterance")
    windows = tab["windows"]
    grid = {} if signal is None else sm.split_grid(signal,frames,windows)
    for i,(v,a,b) in enumerate(windows):
        scores = sm.measures(frames[a:b],row.frames[a:b])
        for group in ("both",row.song,pv.tr.VOWELS[v]):
            stores[group][name].append(scores)
            if i in grid:
                stores[group][name+"_grid"].append(grid[i])


def study(a):
    start = time.perf_counter()
    old = json.loads(a.prior.read_text(encoding="utf8"))
    proof = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (old["script"]!=sha256(Path(po.__file__)) or old["device"]!=a.device
            or any(old["proof"].get(k)!=v for k,v in proof.items() if k!="prior")
            or any(sha256(Path(m.__file__))!=old["helpers"][m.__name__] for m in (pv,po.classic,po.classic.original))):
        raise ValueError("Reproduce the matched original study first")
    po.check_executables(a.engine,a.wavtool)
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    deny = {r.source for r in rows}
    voice = render.Engine(a.updated,a.field,a.updated_timing,a.tuner,correction="mean75",device=a.device)
    banks,_ = pv.profiles(voice,scaling.Atlas.load(a.atlas),pv.references(a.tyc,a.cv),deny)
    bank = banks["all"]
    renderer = phrase.PhraseRenderer(a.tyc,V2Codec(a.checkpoint,a.device,retune_upper=True))
    raw = V2Codec(a.checkpoint,a.device)
    codec = V2Codec(a.checkpoint,a.device)
    models = codec,code_texture.load(codec,"flow8",a.code_model),code_texture.Upper.load(codec,a.upper_model)
    energy.configure(codec,"limit")
    scores = defaultdict(lambda:defaultdict(list))
    with zipfile.ZipFile(a.archive) as z:
        for row,tab,expected in zip(rows,tables,old["counts"],strict=True):
            y = waveform(z,row)
            for entry in diagnostics(row,tab,y,voice,bank,raw,models):
                record(entry,row,tab,scores)
            for entry in perform(a,row,tab,voice,bank,renderer,models,deny,expected):
                record(entry,row,tab,scores)
            print(row.name,round(time.perf_counter()-start,1),flush=True)
    summary = {key:{arm:sm.summarize(v) for arm,v in stats.items()} for key,stats in scores.items()}
    for arm in ("original","unit","clock"):
        f = old["summary"][arm]["all"]
        current = summary["both"][arm]
        if (current["n"]["d10"]!=f["total"]
                or any(abs(current["mean"][k]-f[v])>.0005 for k,v in
                       (("db","db"),("d10","motion"),("step_error","motion_error")))):
            raise ValueError("Matched study did not repeat")
    return dict(inputs=proof,device=a.device,script=sha256(Path(__file__)),summary=summary,
                code={m.__name__:sha256(Path(m.__file__)) for m in (po,pv,sm,perf,ac,render,energy)},
                seconds=time.perf_counter()-start,credit=pv.CREDIT)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","field","tuner","checkpoint","updated","code-model","upper-model",
              "atlas","out","engine","wavtool","prior","updated-timing"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or any(a.out.resolve().is_relative_to(x.resolve())
            for x in (a.tyc,a.cv,a.archive.parent,a.engine.parent,a.wavtool.parent))):
        p.error("Write a new private JSON report outside all source directories")
    torch.set_num_threads(1)
    result = study(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
