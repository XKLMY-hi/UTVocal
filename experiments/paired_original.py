"""Numerical comparison with the installed UTAU engines on two held performances.

Transcribe the given phone times and rounded pitch to common note events. Use
the observed F0 curve everywhere, so this does not evaluate pitch prediction.
One local, verified UTAU bank, no uploads, listening or retained waveforms.
"""
import argparse
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

from experiments import original_phrase as classic, paired_voice as pv, paired_contrast as contrast
from experiments import phrase_audio as pa
from utvocal import analysis_v2 as ac, code_texture, japanese, performance as perf, phrase, score
from utvocal.articulation import INITIALS
from utvocal.dsp import SR,HOP
from utvocal.joint import render, scaling, energy, tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


PAD = 80
SILENCE = ("SP","AP","cl")
NUCLEI = tuple("aiueoN")


def transcribe(phones,script,plan):
    """Start a note on every nucleus. Attach at most the nearest consonant."""
    notes,prior,used = [],-1,set()
    shift = PAD*HOP
    reduced = 0
    if (plan.samples!=len(plan.pitch)*HOP or script.midi.shape!=plan.pitch.shape
            or phones[0].start or abs(phones[-1].stop-plan.samples)>4*HOP
            or any(a.stop!=b.start for a,b in zip(phones,phones[1:]))):
        raise ValueError("Missing or unaligned phone clock")
    for i,p in enumerate(phones):
        if p.symbol not in NUCLEI:
            if p.symbol not in SILENCE and p.symbol not in INITIALS[1:]:
                raise ValueError("Unknown consonant or rest")
            continue
        before = i>0 and phones[i-1].symbol in INITIALS[1:]
        key = (phones[i-1].symbol if before else "")+p.symbol
        if key=="si":
            key = "shi"
            reduced += 1
        kana = japanese.KANA.get("n" if key=="N" else key)
        if not kana:
            raise ValueError("No matching Japanese CV")
        if before:
            used.add(i-1)
        if notes and prior==i-1-int(before):
            notes[-1] = replace(notes[-1],end=p.start+shift)
        n = (p.start+p.stop)//(2*HOP)
        notes.append(score.Note(kana,int(script.midi[n]),p.start+shift,p.stop+shift))
        prior = i
        used.add(i)
    unused = Counter(p.symbol for j,p in enumerate(phones) if j not in used)
    if not notes or any(n.start>=n.end for n in notes):
        raise ValueError("Expected at least one playable vowel")
    s = score.Score(tuple(notes),plan.samples+2*shift)
    return s,np.pad(plan.pitch,(PAD,PAD),mode="edge"),dict(unused=unused,si=reduced,notes=len(notes))


def check_executables(exe,tool):
    if (exe.name.lower()!="resampler.exe" or tool.name.lower()!="wavtool.exe"
            or sha256(exe)!=classic.original.ORIGINAL or sha256(tool)!=classic.WAVTOOL):
        raise ValueError("Use the verified locally installed pair of original UTAU tools")


def original(bank,track,pitch,exe,tool,deny):
    """Re-use the verified grids, invocation and mix from the fixed phrase study."""
    check_executables(exe,tool)
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        if any(root.is_relative_to(p.resolve()) for p in (bank,exe.parent,tool.parent)):
            raise ValueError("Choose scratch space outside all inputs")
        if max(n for j,n,*_ in classic.spans(track) if j is None)>5*SR:
            raise ValueError("Unexpected long rest")
        sf.write(root/"rest.wav",np.zeros(5*classic.R,np.float32),classic.R)
        files,notes,sources = [],[],[]
        for j,u in enumerate(track.units):
            src = (bank/u.entry["wav"]).resolve(strict=True)
            if not src.is_relative_to(bank.resolve()) or sf.info(src).samplerate!=classic.R:
                raise ValueError("Unexpected unit file")
            params,skip,size = classic.command(u,pitch,j,0)
            dest = root/params[0]
            digest = sha256(src)
            if digest in deny:
                raise ValueError("Shared source with real performance")
            shutil.copyfile(src,dest)
            if sha256(dest)!=digest:
                raise ValueError("Source changed during staging")
            sources.append(digest)
            classic.invoke(exe,params,root)
            samples,rate = sf.read(root/params[1],dtype="float32")
            y = classic.original.align(samples,rate,size)
            notes.append(y[skip:skip+u.end-u.start])
            files.append((params[1],skip))
        out,delta = classic.merge(tool,root,track,0,files)
        common = classic.common_mix(track,notes)
    return out,common,dict(calls=len(files),sources=sources,error_44100=delta,
                           linked=sum(not u.entry["alias"].startswith("- ") for u in track.units))


def related(voice,bank,s,pitch,models):
    actor = copy(voice)
    actor.bank = bank
    plan = actor.preview(s)
    state = dict(plan,cents_from_A4=pitch.tolist())
    pred = actor.prepare(s,state)
    if pred.plan.lead or not np.array_equal(pred.plan.pitch,pitch):
        raise ValueError("Different supplied pitch")
    return decode(pred,models)


def decode(pred,models):
    codec,texture,upper = models
    return perf.synthesize(codec,pred,kind=texture,upper=upper)


def measure(x,tab):
    if len(x)!=tab["plan"].samples or not (np.isfinite(x).all() and np.any(x)):
        raise ValueError("Bad waveform or clock")
    frames = ac.analyze(x,version=ac.REFINED)
    windows = tab["windows"]
    env,ok = pv.jp.diag.features(frames,windows)
    pred = pv.jp.diag.retrieve(env,ok,tab["templates"])
    diff = abs(env-tab["truth"]).mean(-1)*tr.DB
    centers = np.array([(a+b)*HOP//2 for _,a,b in windows])
    size = SR//20
    samples = np.lib.stride_tricks.sliding_window_view(np.pad(x,size//2),size)[centers]
    measured = pa.track(samples.reshape(-1),max_hz=1200.)[::size//(2*HOP)]
    pitch = tab["plan"].pitch
    desired = np.interp(centers/HOP-.5,np.arange(len(pitch)),pitch)
    cents = abs(1200*np.log2(measured/440.)-desired)
    return dict(env=env,ok=ok,pred=pred,db=diff,cents=cents,motion=pa.motion(frames,windows),
                peak=float(np.max(abs(x))),frames=frames)


def summarize(rows,tables,values,meter):
    v = np.concatenate([t["labels"] for t in tables])
    song = np.concatenate([np.repeat(r.song,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    takes = np.concatenate([np.repeat(r.name,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    y = np.vstack([t["truth"] for t in tables])
    midi = np.concatenate([t["midi"] for t in tables])
    templates = np.vstack([t["templates"] for t in tables])
    motion = np.concatenate([pa.motion(r.frames,t["windows"]) for r,t in zip(rows,tables,strict=True)])
    gallery,complete = contrast.local_gallery(y,v,midi,takes)
    if len(v)!=152 or not complete.all() or len(np.unique(takes))!=9:
        raise ValueError("Missing paired examples")
    signals = {tag:{k:np.concatenate([r[k] for r in group]) for k in ("env","ok","pred","db","cents","motion")}
               for tag,group in values.items()}
    common = np.isfinite(np.stack([r["cents"] for r in signals.values()])).all(0)
    masks = dict(all=np.ones(len(v),bool),**{k:song==k for k in pv.TAKES},
                 **{letter:v==i for i,letter in enumerate(tr.VOWELS)})
    summary = {}
    for tag,r in signals.items():
        base = signals["original"]
        different = r["db"]-base["db"]
        local = pv.jp.diag.retrieve(r["env"],r["ok"],gallery)
        info = dict(contrast=contrast.metrics(r["env"],y,r["ok"],v,midi,takes,templates),
                    peak=max(q["peak"] for q in values[tag]),
                    onsets=pv.onsets(meter,rows,[q["frames"] for q in values[tag]])["whole"])
        for mode,m in masks.items():
            selected = (m&common)
            delta = different[m]
            info[mode] = dict(total=int(m.sum()),db=float(r["db"][m].mean()),rejected=int((~r["ok"][m]).sum()),
                              macro_db=float(np.mean([r["db"][m&(v==j)].mean() for j in np.unique(v[m])])),
                              motion=float(r["motion"][m].mean()),actual=float(motion[m].mean()),
                              motion_error=float(abs(r["motion"]-motion)[m].mean()),
                              win=int((delta<0).sum()),tie=int((delta==0.).sum()),
                              across=int((r["pred"][m]==v[m]).sum()),within=int((local[m]==v[m]).sum()),
                              measured=int(np.isfinite(r["cents"][m]).sum()),hit=int((r["cents"][m]<=50).sum()),
                              common=int(selected.sum()),mae=float(r["cents"][selected].mean()) if selected.any() else None)
        summary[tag] = info
    return summary


def run(a):
    tic = time.perf_counter()
    exe,tool = a.engine.resolve(strict=True),a.wavtool.resolve(strict=True)
    check_executables(exe,tool)
    prior = json.loads(a.previous.read_text(encoding="utf8"))
    files = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if (prior["proof"]["script"]!=sha256(Path(pv.__file__)) or prior["device"]!=a.device
            or any(files[k]!=v for k,v in prior["proof"]["inputs"].items())):
        raise ValueError("Reproduce paired_voice first, including the original device")
    meter = pv.ip.Probe.read(a.probe,a.device)
    main = render.Engine(a.joint_model,a.field,a.timing,a.tuner,correction="mean75",device=a.device)
    updated = render.Engine(a.updated,a.field,a.updated_timing,a.tuner,correction="mean75",device=a.device)
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    deny = {r.source for r in rows}
    banks,details = pv.profiles(main,scaling.Atlas.load(a.atlas),pv.references(a.tyc,a.cv),deny)
    if details!=prior["reference"]:
        raise ValueError("Changed private source")
    renderer = phrase.PhraseRenderer(a.tyc,V2Codec(a.checkpoint,a.device,retune_upper=True))
    codec = V2Codec(a.checkpoint,a.device)
    models = codec,code_texture.load(codec,"flow8",a.code_model),code_texture.Upper.load(codec,a.upper_model)
    energy.configure(codec,"limit")
    values = defaultdict(list)
    counts = []
    for row,tab in zip(rows,tables,strict=True):
        s,pitch,stat = transcribe(row.phones,tab["script"],tab["plan"])
        p = renderer.prepare(s,flat=True)
        if p.lead or p.samples!=s.samples:
            raise ValueError("Unexpected leading time")
        real,mixed,usage = original(a.tyc,p,pitch,exe,tool,deny)
        counts.append(dict(**stat,**usage))
        outputs = {"original":real,"remix":mixed,"unit":renderer.render(p,pitch)}
        for label,model in (("aux",main),("clock",updated)):
            outputs[label] = related(model,banks["all"],s,pitch,models)
        outputs["generic"] = related(updated,banks["population"],s,pitch,models)
        outputs["other"] = related(updated,banks["CV"],s,pitch,models)
        outputs["single"] = related(updated,banks["_G4"],s,pitch,models)
        for name,wave in outputs.items():
            if len(wave)!=len(pitch)*HOP:
                raise ValueError("Incompatible output lengths")
            values[name].append(measure(wave[PAD*HOP:-PAD*HOP],tab))
        aligned = pv.prediction(main,tab["script"],tab["plan"],banks["all"],.75)
        values["labels"].append(measure(decode(aligned,models),tab))
        print(row.name,len(p.units),usage["error_44100"],round(time.perf_counter()-tic,1),flush=True)
    result = summarize(rows,tables,values,meter)
    known = prior["summary"]["both"]["pcm/all"]
    if (abs(result["labels"]["all"]["db"]-known["db"])>.0005
            or result["labels"]["all"]["across"]!=known["correct"]):
        raise ValueError("Controlled baseline mismatch")
    return dict(credit=pv.CREDIT,proof=files,script=sha256(Path(__file__)),device=a.device,counts=counts,
                helpers={m.__name__:sha256(Path(m.__file__)) for m in (pv,classic,classic.original,contrast,pa,
                         ac,score,perf,phrase,render,energy)},summary=result,seconds=time.perf_counter()-tic)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","probe","joint-model","field","timing","tuner","checkpoint","updated",
              "code-model","upper-model","atlas","out","engine","wavtool","previous","updated-timing"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix.lower()!=".json" or any(args.out.resolve().is_relative_to(x.resolve())
            for x in (args.tyc,args.cv,args.archive.parent,args.engine.parent,args.wavtool.parent))):
        p.error("Write a fresh JSON report outside all source and installation directories")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
