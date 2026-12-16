"""Score multiple stochastic draws against held notes as distributions.

Draw motion on the complete predicted vowel timeline before extracting the
240 ms analysis contexts. Neither measured F0 nor real amplitude or alignment
controls generation. The real vowel centers are used by the meter only.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import fit_variation, refine_data as data, recover_motion as trial
from experiments import joint_scores as sc, joint_panel as jp
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.dsp import HOP
from utvocal.joint import render, tract as tr, variation as var
from utvocal.joint.options import Transitions
from utvocal.provenance import sha256


DRAWS = (6107,9341,2727,310)
GAINS = (0.,.5,1.,1.5,2.)
METHODS = ("trained","white")


def fair_score(draws,truth):
    """Finite ensemble estimate of E|X-y| - E|X-X'|/2 at each coordinate."""
    m = len(draws)
    if m<2 or draws.shape[1:]!=truth.shape:
        raise ValueError("Need multiple matched draws")
    gap = sum(abs(draws[i]-draws[j]) for i in range(m) for j in range(i))
    return abs(draws-truth).mean(0)-gap/(m*(m-1))


def verify_model(path,root):
    model = var.Model.load(path)
    d = model.proof
    if (d.get("split")!="train" or d["script"]!=sha256(Path(fit_variation.__file__))
            or d["code"][var.__name__]!=sha256(Path(var.__file__)) or set(d["data"])!={"nit","pjs"}):
        raise ValueError("Require verified training-only acoustic motion estimates")
    for singer,doc in d["data"].items():
        rows = trial.cache.manifest(root/singer,singer)["rows"]
        training = sorted({r["song"] for r in rows.values() if r["split"]=="train"})
        if doc["source"]!=sha256(root/singer/"index.json") or doc["songs"]!=training:
            raise ValueError("Mismatched training songs")
    return model


@dataclass(frozen=True)
class Song:
    name: str
    timeline: object
    controls: np.ndarray
    f0: np.ndarray
    crops: np.ndarray

    def draw(self,model,amount,seed):
        value = model.apply(self.controls,self.timeline,amount,seed=seed)
        if (not np.array_equal(value[:,:ac.ENV.start],self.controls[:,:ac.ENV.start])
                or not np.array_equal(value[:,ac.ENV.stop:],self.controls[:,ac.ENV.stop:])
                or not np.array_equal(value[~self.timeline.vowels],self.controls[~self.timeline.vowels])):
            raise ValueError("Non-envelope change, or changed a consonant")
        return value[self.crops]


def setup(songs,voice,tuner,bank):
    # Generate controls and pitch before accessing each waveform target.
    parts = []
    for song in songs:
        plan,script,_,_ = sc.design(song.items,voice.timing,tuner)
        y = voice.prior.predict(script,bank.bank,plan=plan)
        x = render.apply(y,script,bank.bank,voice.anchor)
        row = song.target
        if row.song in bank.songs or row.split not in ("valid","test"):
            raise ValueError("Reference must not see evaluation songs")
        mid = np.array([(a+b)//2 for _,a,b in jp.windows(row)],dtype=int)
        ix = mid[:,None]+np.arange(trial.LENGTH)-trial.MID+plan.lead//HOP
        if (not len(mid) or plan.lead%HOP or ix.min()<0 or ix.max()>=len(x)):
            raise ValueError("Scoring windows outside score context")
        parts.append(Song(row.song,script,x,plan.pitch,ix))
    return parts


def summarize(clips,waves,pitch):
    if len(waves)!=len(DRAWS):
        raise ValueError("Use all seeds")
    outputs = [trial.central(y,clips,pitch) for y in waves]
    measured = np.stack([r[0] for r in outputs])
    local = outputs[0][1]
    errors = np.stack([r[2] for r in outputs])
    goal = np.vstack([x[i:j] for x,(_,i,j) in zip(clips.x,clips.windows,strict=True)])
    real = tr.zero_gain(goal[:,ac.ENV].astype(float))*tr.DB
    results = tr.zero_gain(measured[...,ac.ENV].astype(float))*tr.DB
    decisions = []
    for pred in measured:
        y,valid = jp.diag.features(pred,local)
        decisions.append(jp.diag.retrieve(y,valid,clips.gallery))
    decisions = np.stack(decisions)
    cells = []
    for t,(_,i,j) in enumerate(local):
        y = real[i:j]
        draws = results[:,i:j]
        obs = y[2:]-y[:-2]
        gen = draws[:,2:]-draws[:,:-2]
        motion = abs(gen).mean((1,2))
        true = abs(obs).mean()
        diff = (draws-y).mean(1)
        denom = np.linalg.norm(gen,axis=(1,2))*np.linalg.norm(obs)
        coord = fair_score(gen,obs)
        cells.append(dict(velocity=float(coord.mean()),center=float(fair_score(draws.mean(1),y.mean(0)).mean()),
                          point=float(fair_score(draws,y).mean()),motion=float(motion.mean()),goal=float(true),
                          step_error=float(abs(motion-true).mean()),vector_error=float(abs(gen-obs).mean()),
                          alignment=float(np.mean((gen*obs).sum((1,2))/np.maximum(denom,1.e-10))),
                          db=float(abs(diff).mean()),spread=float(np.std(draws.mean(1),axis=0,ddof=1).mean()),
                          low=float(coord[:,tr.FREQ<=1500].mean()),high=float(coord[:,tr.FREQ>=3500].mean()),
                          hit=float((decisions[:,t]==clips.labels[t]).mean()),pitch=float((errors[:,t]<=50.).mean())))
    def average(rows):
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    by_song = {str(k):average([r for r,n in zip(cells,clips.source,strict=True) if n==k])
               for k in sorted(set(clips.source))}
    return dict(n=len(local),mean=average(cells),songs=by_song,
                correct=[int((v==clips.labels).sum()) for v in decisions],
                within=[int((e<=50).sum()) for e in errors],
                missing=[int((~np.isfinite(e)).sum()) for e in errors],
                peak=max(float(np.max(abs(y))) for y in waves))


@torch.inference_mode()
def draw_wave(songs,model,amount,decoder,seed):
    codec,texture,upper = decoder
    rows = np.concatenate([s.draw(model,amount,seed+1009*i) for i,s in enumerate(songs)])
    pitch = np.concatenate([s.f0[s.crops] for s in songs])
    waves = []
    for i in range(0,len(rows),trial.BATCH):
        p = torch.as_tensor(rows[i:i+trial.BATCH],dtype=torch.float32,device=codec.device)
        f0 = torch.as_tensor(pitch[i:i+trial.BATCH],dtype=torch.float32,device=codec.device)[...,None]
        spec = perf.residual(codec,p,texture,seed=seed+i)
        spec = upper.apply(codec,p,spec,f0)
        waves.append(codec.render(spec,p,f0,None,None,seed=seed+i).cpu().numpy())
    return np.vstack(waves),pitch


def selection(reports):
    # Use a strictly proper score on the slope distribution, with equal
    # weight per singer and song. Report absolute errors separately.
    result = {}
    for method in METHODS:
        surface = {}
        for amount in GAINS:
            arm = method+"/"+str(amount) if amount else "base"
            value = float(np.mean([np.mean([s["velocity"] for s in r[arm]["songs"].values()])
                                   for r in reports.values()]))
            surface[arm]=value
        result[method] = dict(surface=surface,best=min(surface,key=surface.get))
    return result


def evaluate(a):
    start = time.perf_counter()
    model = verify_model(a.model,a.data)
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,correction="mean75",device=a.device)
    tuner = Transitions.load(a.intonation,voice.proof["tuner"])
    decoder = trial.models(a)
    proof = dict(device=a.device,script=sha256(Path(__file__)),seeds=list(DRAWS),
                 inputs={k:sha256(v) for k,v in vars(a).items() if k!="valid" and isinstance(v,Path) and v.is_file()},
                 code={m.__name__:sha256(Path(m.__file__)) for m in
                       (trial,fit_variation,data,jp,sc,var,render,tr,perf,ac)})
    if a.valid:
        prior = json.loads(a.valid.read_text(encoding="utf8"))
        if (prior["proof"]!=proof or prior["split"]!="valid" or prior["selection"]!=selection(prior["reports"])):
            raise ValueError("Need matching fixed validation choices")
        decision = prior["selection"]
        systems = list(dict.fromkeys(["base"]+[d["best"] for d in decision.values()]))
    else:
        systems = ["base"]+[m+"/"+str(g) for m in METHODS for g in GAINS if g]
    rows,_ = data.scores(a,a.split)
    banks = data.banks(voice.prior.projection,a.data)["full"]
    reports = defaultdict(dict)
    for name in ("nit","pjs"):
        group = [s for s in rows if s.target.singer==name]
        songs = setup(group,voice,tuner,banks[name])
        clips = trial.gather([s.target for s in group])
        if not np.array_equal(np.concatenate([np.repeat(s.name,len(s.crops)) for s in songs]),clips.source):
            raise ValueError("Meter and score crop order differ")
        print(name,len(songs),len(clips.x),round(time.perf_counter()-start,1),flush=True)
        for key in systems:
            method,amount = ("trained",0.) if key=="base" else key.split("/")
            active = model.baseline(method)
            waves = []
            for seed in DRAWS:
                wave,pitch = draw_wave(songs,active,float(amount),decoder,seed)
                waves.append(wave)
            r = summarize(clips,waves,pitch)
            reports[name][key] = r
            print(name,key,[round(r["mean"][k],4) for k in ("velocity","motion","step_error","db")],
                  round(time.perf_counter()-start,1),flush=True)
    return dict(selection=decision if a.valid else selection(reports),reports=reports,proof=proof,
                split=a.split,valid=sha256(a.valid) if a.valid else None,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","data","nit","pjs","timing","tuner","intonation","joint-model","field",
              "checkpoint","code-model","upper-model","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--valid",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (bool(a.valid)!=(a.split=="test") or a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.data,a.nit,a.pjs))):
        p.error("Write a new JSON result outside the data. Use --valid only and always with --split test")
    torch.set_num_threads(1)
    result = evaluate(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
