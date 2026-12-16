"""Learn the time course of a pitch transition, using only scored training songs.

Held-out selection is a conditional diagnostic on reliable observations. Large
errors, octave mismatches and missing coverage are retained in the independent
song benchmark. This experiment never receives a voicebank or evaluation voice.
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal import acoustic as am,analysis_v2 as ac
from utvocal.dsp import SR,HOP
from utvocal.provenance import sha256
from utvocal.svs import checks,glide as gl,precision,score_data as sd,storage,training as tr


RADIUS = int(gl.SPAN*SR/HOP)+1


def examples(row,p):
    if row["domain"] not in ("nit","pjs","fixture") or not row["notes"]:
        raise ValueError("Require independent notation")
    timepoints,first,change,length,x = gl.events(am.units(sd.notes(row)))
    if not len(x):
        return
    indices = (np.floor(timepoints/HOP).astype(int)[:,None]+np.arange(-RADIUS,RADIUS))
    t = ((indices+.5)*HOP-timepoints[:,None])/SR
    limits = np.minimum(length*.48,gl.SPAN)
    window = (t>=-limits[:,:1])&(t<limits[:,1:])
    ok = window&(indices>=0)&(indices<len(p))
    y = p[indices.clip(0,len(p)-1)]
    valid = ok&(y[...,ac.STRENGTH]>.80)&(y[...,ac.LEVEL]>-1.)
    diff = y[...,ac.PITCH]-first[:,None]
    low,high = np.minimum(0.,change)[:,None],np.maximum(0.,change)[:,None]
    valid &= (diff>=low-300.)&(diff<=high+300.)
    for i in np.flatnonzero(valid.sum(1)>=4):
        yield x[i],length[i],t[i],change[i],np.where(valid[i],diff[i],0.),valid[i]


class Data:
    def __init__(self,store,role,device):
        items,groups,keys = [],[],[]
        self.role = role
        for i,r in enumerate(store.rows):
            if r["split"]!=role or not r["notes"]:
                continue
            for sample in examples(r,store.recording(i)[1]):
                items.append(sample)
                groups.append(r["domain"])
                keys.append(i)
        if not items:
            raise ValueError("No transitions to learn")
        self.indices = set(keys)
        self.tensors = tuple(torch.as_tensor(np.stack(v),dtype=torch.float32,device=device)
                             for v in zip(*items,strict=True))
        self.coverage = dict(Counter(groups))
        self.groups = np.asarray(groups)
        per_song = Counter(keys)
        self.keys = np.asarray(keys)
        prob = np.asarray([1./math.sqrt(per_song[k]) for k in keys])
        for k in self.coverage:
            m = self.groups==k
            prob[m] /= prob[m].sum()
        self.prob = prob/prob.sum()

    def draw(self,rng,n):
        if self.role!="train" or n<1:
            raise ValueError("Updates require training examples")
        indices = rng.choice(len(self.prob),n,p=self.prob)
        return tuple(y[indices] for y in self.tensors)


def prediction(model,values):
    x,length,t,change,y,m = values
    params = model(x,length)
    return gl.profile(t,change,(length*.48).clamp(max=gl.SPAN),params),params


def objective(model,values,slope):
    x,length,t,change,y,m = values
    pred,params = prediction(model,values)
    delta = (pred-y)/100.
    def cost(error,mask):
        mass = mask.sum(1)
        huber = torch.sqrt(error.square()+.22**2)-.22
        return ((huber*mask).sum(1)/mass.clamp_min(1.)).sum()/(mass>0.).sum().clamp_min(1)
    score = cost(delta,m*(1.+(t.abs()<.08).float()))
    if slope:
        for lag in (6,18):
            score = score+.5*slope*cost(delta[:,lag:]-delta[:,:-lag],m[:,lag:]*m[:,:-lag])
    return score+.01*(params[:,2:]/50.).square().mean()


@torch.no_grad()
def evaluate(model,data):
    if data.role!="valid":
        raise ValueError("Select on complete independent validation songs")
    model.eval()
    pred,params = prediction(model,data.tensors)
    x,length,t,change,y,m = data.tensors
    delta = pred-y
    reliable = m*(t.abs()<.08)
    def errors(err,valid):
        avg = (abs(err)*valid).sum(1)/valid.sum(1).clamp_min(1.)
        return avg.masked_fill(valid.sum(1)<1.,torch.nan).cpu().numpy()
    absolute = errors(delta,reliable)
    pair = errors(delta[:,18:]-delta[:,:-18],reliable[:,18:]*reliable[:,:-18])
    leaps = abs(change.cpu().numpy())>=300.
    metrics = {}
    for group in data.coverage:
        mask = data.groups==group
        def avg(z,selected):
            observations = []
            for key in np.unique(data.keys[selected]):
                row = z[(data.keys==key)&selected&np.isfinite(z)]
                if len(row):
                    observations.append(row.mean())
            if not observations:
                raise ValueError("Insufficient independent voiced transitions")
            return float(np.mean(observations))
        overall = avg(absolute,mask)
        leap = avg(absolute,mask&leaps)
        motion = avg(pair,mask)
        metrics[group] = dict(absolute=overall,leap=leap,motion=motion,score=.5*overall+.3*leap+.2*motion)
    score = float(np.mean([v["score"] for v in metrics.values()]))
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite portamento validation")
    return dict(score=score,domains=metrics,mean=params.mean(0).cpu().tolist())


def fit(store,train,valid,a,path,*,bends,slope,seed):
    if (train.indices&valid.indices or train.role!="train" or valid.role!="valid"
            or not 1<=a.steps<=30000 or not 1<=a.interval<=a.steps or not 0<=slope<=2.):
        raise ValueError("Require independent songs and a bounded fit")
    tr.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(a.device)
    spec = gl.Structure(a.width,bends)
    network = gl.Glide(spec).to(device)
    avg = deepcopy(network).eval().requires_grad_(False)
    opt = precision.adam(network,device,.003,(.9,.98))
    proof = dict(structure=asdict(spec),data=store.sha,partition=storage.digest(storage.lineage(store.meta)),
                 steps=a.steps,interval=a.interval,batch=a.batch,seed=seed,slope=slope,device=tr.environment(device),
                 module=sha256(Path(gl.__file__)),code=tr.fingerprint("score"),script=sha256(Path(__file__)))
    start = time.perf_counter()
    best,history = None,[]
    for i in range(1,a.steps+1):
        opt.param_groups[0]["lr"] = .003*min(1.,i/60.)*(.55+.45*math.cos(math.pi*i/a.steps))
        opt.zero_grad(set_to_none=True)
        loss = objective(network,train.draw(rng,a.batch),slope)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        precision.ema(avg,network,i)
        if i%a.interval==0 or i==a.steps:
            r = dict(step=i,**evaluate(avg,valid))
            history.append(r)
            if best is None or r["score"]<best["score"]:
                best = r
                choice = dict(format=gl.FORMAT,proof=proof,selection=r,weights=tr.cpu_state(avg.state_dict()))
    path.mkdir(parents=True,exist_ok=False)
    tr.atomic(path/gl.FILE,choice,binary=True)
    tr.atomic(path/"report.json",dict(proof=proof,sha256=sha256(path/gl.FILE),history=history,
              selected=best["step"],train=train.coverage,valid=valid.coverage,seconds=time.perf_counter()-start))
    gl.selected(path,1.)
    print(path.name,"best",best["step"],round(best["score"],3),"width/bend",np.round(best["mean"],4),
          "domains",best["domains"],flush=True)


def run(a):
    torch.set_num_threads(a.threads)
    store = tr.load_corpus(a.data,checks.recipe("pretrain"),controls_only=True)
    device = torch.device(a.device)
    train,valid = [Data(store,k,device) for k in ("train","valid")]
    print("transitions",train.coverage,valid.coverage,flush=True)
    if a.study:
        for k,bends,slope,seed in (("plain",False,0.,a.seed),("slope",False,.6,a.seed),
                       ("bend",True,0.,a.seed),("both",True,.6,a.seed),
                       ("second",True,.6,a.seed+1),("third",True,.6,a.seed+2)):
            fit(store,train,valid,a,a.out/k,bends=bends,slope=slope,seed=seed)
    else:
        fit(store,train,valid,a,a.out,bends=not a.simple,slope=a.slope,seed=a.seed)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--study",action="store_true")
    p.add_argument("--simple",action="store_true")
    p.add_argument("--slope",type=float,default=.6)
    for k,v in dict(threads=1,steps=1800,interval=100,width=48,batch=128,seed=92065).items():
        p.add_argument("--"+k,type=int,default=v)
    a = p.parse_args()
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or
            not 1<=a.threads<=32 or not 1<=a.batch<=1024):
        p.error("Use a fresh output, valid batch and thread count")
    run(a)
