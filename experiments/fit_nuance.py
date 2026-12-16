"""Fit conditional dynamics on voiced Japanese vowels and optional VocalSet tones.

This conditional check supplies a *measured* high-pass modulation driver and
one static color per validation crop. It does not measure score interpretation.
Use svs_dynamics.py to test fully autonomous singing after export.
"""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
from dataclasses import asdict,dataclass
import math
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.svs import checks,nuance as nu,precision,storage,training as tr


STYLES = ("straight","vibrato","slow_forte","slow_piano","forte","pp","messa","belt","breathy")


@dataclass(frozen=True)
class Sample:
    role: str
    group: str
    voice: str
    index: int
    key: int
    color: np.ndarray
    guide: np.ndarray
    target: np.ndarray
    start: int = 0


def spans(r):
    if r["domain"] in ("nit","pjs","fixture") and r["notes"]:
        start = 0
        for phoneme,end,midi in r["phones"]:
            if phoneme in tuple(nu.tr.VOWELS):
                yield phoneme,(start+HOP//2)//HOP+5,(end+HOP//2)//HOP-5,midi
            start = end
    elif (r["domain"]=="vocalset" and r["vowel"] in tuple(nu.tr.VOWELS) and
          r["style"].split("/")[-1] in STYLES):
        yield r["vowel"],0,r["frames"],None


def observe(x,vowel,midi):
    """Local residuals in dB. Remove gain, slow drift and sub-analysis chatter."""
    if x.shape!=(nu.HOLD,ac.CHANNELS) or not np.isfinite(x).all():
        raise ValueError("Use one complete voiced segment")
    color = nu.condition(vowel,midi,x[:,ac.ENV].mean(0))
    level = x[:,ac.LEVEL]
    env = x[:,ac.ENV]
    bands = x[:,ac.BANDS][:,:6]-level[:,None]
    y = np.column_stack((level,env-env.mean(1,keepdims=True),bands)).astype(np.float64)
    def blur(a,std):
        return gaussian_filter1d(a,std,axis=0,mode="reflect")
    residual = (blur(y,1.)-blur(y,18.))*nu.tr.DB
    normalized = (residual/nu.SIGMA).clip(-4.,4.)
    cents = x[:,ac.PITCH].astype(np.float64)
    g = (blur(cents,2.)-blur(cents,16.))/70.
    return color,g.clip(-2.,2.).astype(np.float32),normalized.astype(np.float32)


def collect(store,role,*,songs_only=False):
    if role not in storage.ROLES or songs_only and role!="train":
        raise ValueError("Validate on the complete fixed panel")
    for index,r in enumerate(store.rows):
        if r["split"]!=role or (songs_only and r["domain"]=="vocalset"):
            continue
        intervals = list(spans(r))
        if not intervals:
            continue
        p = store.recording(index)[1]
        for vowel,a,b,note in intervals:
            if b-a<nu.HOLD:
                continue
            x = p[a:b]
            good = (x[:,ac.STRENGTH]>=.75)&(x[:,ac.LEVEL]>-1.)
            edges = np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2)
            for lo,hi in edges:
                if hi-lo<nu.HOLD:
                    continue
                # Deterministic, disjoint crops. No nearest-neighbor windows
                # from the same recording can ever cross the split.
                total = (hi-lo)//nu.HOLD
                offset = (hi-lo-total*nu.HOLD)//2
                for k in range(total):
                    j = int(lo+offset+k*nu.HOLD)
                    z = x[j:j+nu.HOLD]
                    pitch = z[:,ac.PITCH]
                    if (np.ptp(pitch)>325. or abs(np.diff(pitch)).max()>55. or
                            np.ptp(z[:,ac.LEVEL])*nu.tr.DB>14.):
                        continue
                    # Exercises have no score. Use only a coarse register per crop.
                    key = note if note is not None else int(round(69.+np.median(pitch)/100.))
                    if not 30<=key<=95 or abs(np.median(pitch)-(key-69)*100.)>300.:
                        continue
                    yield Sample(role,r["domain"],r["voice"],index,nu.tr.VOWELS.index(vowel),
                                 *observe(z,vowel,key),start=int(a+j))


class Study:
    def __init__(self,rows,device):
        if not rows or len({s.role for s in rows})!=1:
            raise ValueError("Expected a nonempty homogeneous partition")
        self.role = rows[0].role
        self.indices = {s.index for s in rows}
        self.count = len(rows)
        self.groups = defaultdict(list)
        for i,r in enumerate(rows):
            self.groups[r.group].append(i)
        self.coverage = {g:dict(windows=len(ids),recordings=len({rows[i].index for i in ids}),
                         singers=len({rows[i].voice for i in ids}),
                         vowels=np.bincount([rows[i].key for i in ids],minlength=nu.tr.K).tolist())
                         for g,ids in self.groups.items()}
        speakers = Counter((s.group,s.voice) for s in rows)
        singers = Counter(k[0] for k in speakers)
        classes = Counter((s.group,s.voice,s.key) for s in rows)
        # Equalize NIT and PJS. Balance exercises by singer, then partly by vowel.
        weights = []
        for r in rows:
            sp = r.group,r.voice
            mass = {"nit":.31,"pjs":.31,"vocalset":.38,"fixture":1.}[r.group]
            n = speakers[sp]
            adjust = np.sqrt(n/(nu.tr.K*classes[sp+(r.key,)]))
            weights.append(mass/singers[r.group]/n*adjust)
        self.prob = np.asarray(weights)/sum(weights)
        def tensor(name):
            return torch.as_tensor(np.stack([getattr(s,name) for s in rows]),device=device)
        self.tensors = tensor("color")[:,None],tensor("guide"),tensor("target")
        if not all(t.isfinite().all() for t in self.tensors):
            raise ValueError("Nonfinite learning target")

    def draw(self,rng,n):
        if self.role!="train" or n<1:
            raise ValueError("Draw from training only")
        indices = rng.choice(self.count,n,p=self.prob)
        return tuple(y[indices] for y in self.tensors)


def group_error(x):
    return (.34*x[...,0].square().mean()+.46*x[...,nu.SHAPE].square().mean()
            +.20*x[...,nu.BAND].square().mean())


def loss(model,batch,generator,*,regularizer=.1):
    color,guide,y = batch
    def draw(*shape):
        return torch.rand(shape,device=y.device,generator=generator)
    # Drop only color, never substitute the query's performed trajectory.
    present = (draw(len(y),1,1)>.22).float()
    color = torch.cat([color[...,:-nu.N],color[...,-nu.N:]*present],dim=-1)
    guide = guide*(draw(len(y),1)>.10).float()
    z = model.latent(guide,generator)
    t = draw(len(y),1,1)
    v = model(z*(1.-t)+t*y,t,color,guide)
    err = v-(y-z)
    fit = group_error(err)
    if regularizer:
        # Work at two lags. Avoid pushing all energy into single-frame jitter.
        fit = fit+regularizer*(group_error(err[:,1:]-err[:,:-1])+
                              group_error(err[:,8:]-err[:,:-8])*.5)
    return fit


def statistics(x,guide):
    """One row per segment. A change of pitch or recording gain is not a target."""
    a = x[:,:,0]
    p = guide-guide.mean(1,keepdims=True)
    r = a-a.mean(1,keepdims=True)
    corr = (p*r).sum(1)/(p.norm(dim=1)*r.norm(dim=1)).clamp_min(1.e-5)
    result = dict(correlation=corr)
    for name,z in (("amp",x[:,:,:1]),("env",x[:,:,nu.SHAPE]),("bands",x[:,:,nu.BAND])):
        for lag in (2,8,16,32):
            result[name+str(lag*5)] = (z[:,lag:]-z[:,:-lag]).abs().mean((1,2))
    for name,z in (("env",x[:,:,nu.SHAPE]),("bands",x[:,:,nu.BAND])):
        result[name+"_slope"] = (z[:,:,1:]-z[:,:,:-1]).abs().mean((1,2))
    return result


@torch.no_grad()
def evaluate(model,data,device,steps=5,limit=512):
    if data.role!="valid":
        raise ValueError("Expected a held-out conditional panel")
    model.eval()
    rng = precision.generator(device,91824,0,0)
    domains = {}
    for group,items in data.groups.items():
        indices = np.asarray(items)
        if len(indices)>limit:
            indices = indices[np.random.default_rng(91824).choice(len(items),limit,replace=False)]
        real,fake = defaultdict(list),defaultdict(list)
        for first in range(0,len(indices),64):
            ids = indices[first:first+64]
            color,g,y = (v[ids] for v in data.tensors)
            est = model.sample(color,g,rng,steps)
            for out,track in ((real,y),(fake,est)):
                for key,v in statistics(track,g).items():
                    out[key].extend(v.cpu().tolist())
        detail = {}
        for name,values in real.items():
            a,b = np.asarray(values),np.asarray(fake[name])
            scale = 1. if name=="correlation" else max(.1,float(a.mean()))
            mae = np.mean(abs(np.sort(a)-np.sort(b)))/scale
            detail[name] = dict(real=float(a.mean()),sung=float(b.mean()),diff=float(mae))
        err = np.mean([v["diff"] for k,v in detail.items() if k!="correlation"])
        domains[group] = dict(score=float(.8*err+.2*detail["correlation"]["diff"]),
                              windows=len(indices),detail=detail)
    score = float(np.mean([v["score"] for v in domains.values()]))
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite held-out modulation statistics")
    return dict(score=score,domains=domains)


def run(a,store):
    if (not 1<=a.steps<=100000 or not 1<=a.interval<=a.steps or not 1<=a.batch<=256
            or not 0.<=a.regularizer<=1. or not 0.00001<=a.rate<=.01):
        raise ValueError("Invalid training budget or regularization")
    device = torch.device(a.device)
    tr.seed(a.seed)
    tic = time.perf_counter()
    rng = np.random.default_rng(a.seed)
    samples = list(collect(store,"train",songs_only=a.songs_only))
    train = Study(samples,device)
    del samples
    valid = Study(list(collect(store,"valid")),device)
    if train.indices&valid.indices:
        raise ValueError("Overlapping modulation targets")
    coverage = dict(train=train.coverage,valid=valid.coverage)
    print("windows",train.count,valid.count,coverage,flush=True)
    spec = nu.Structure(a.width,a.depth,not a.independent,not a.white)
    model = nu.Motion(spec).to(device)
    avg = deepcopy(model).eval().requires_grad_(False)
    opt = precision.adam(model,device,a.rate,(.9,.97))
    proof = dict(steps=a.steps,seed=a.seed,batch=a.batch,interval=a.interval,rate=a.rate,regularizer=a.regularizer,
                 data=store.sha,partition=storage.digest(storage.lineage(store.meta)),structure=asdict(spec),
                 module=sha256(Path(nu.__file__)),script=sha256(Path(__file__)),code=tr.fingerprint("score"),
                 device=tr.environment(device),songs_only=a.songs_only)
    print("parameters",precision.parameters(model),"prepared",round(time.perf_counter()-tic,2),flush=True)
    history = []
    best = None
    elapsed = time.perf_counter()
    windows = min(100,a.interval)
    for i in range(1,a.steps+1):
        base = min(1.,i/min(300.,max(10.,a.steps/12.)))
        opt.param_groups[0]["lr"] = a.rate*base*(.1+.9*(.5+.5*math.cos(math.pi*i/a.steps)))
        batch = train.draw(rng,a.batch)
        generator = precision.generator(device,a.seed,i,25)
        opt.zero_grad(set_to_none=True)
        fit = loss(model,batch,generator,regularizer=a.regularizer)
        fit.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        precision.ema(avg,model,i)
        if i%windows==0:
            tr.sync(device)
            print("step",i,"fit",round(fit.item(),5),
                  round((time.perf_counter()-elapsed)*1000/windows,2),"ms",flush=True)
            elapsed = time.perf_counter()
        if i%a.interval==0 or i==a.steps:
            row = dict(step=i,**evaluate(avg,valid,device))
            history.append(row)
            if best is None or row["score"]<best["score"]:
                best = row
                choice = dict(format=nu.FORMAT,proof=proof,validation=best,weights=tr.cpu_state(avg.state_dict()))
                if i==min(a.steps,a.interval):
                    a.out.mkdir(parents=True,exist_ok=False)
                tr.atomic(a.out/nu.NAME,choice,binary=True)
            report = dict(proof=proof,coverage=coverage,history=history,selected=best["step"],
                          sha256=sha256(a.out/nu.NAME),seconds=time.perf_counter()-tic)
            tr.atomic(a.out/"report.json",report)
            print("valid",i,round(row["score"],5),"best",best["step"],round(report["seconds"],1),"s",flush=True)
            elapsed = time.perf_counter()
    nu.selected(a.out,1.,"joint",5)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--independent",action="store_true",help="Remove the supplied vibrato driver")
    p.add_argument("--white",action="store_true",help="Use white latent noise in the flow")
    p.add_argument("--songs-only",action="store_true",help="Exclude exercises from training only")
    p.add_argument("--rate",type=float,default=.00065)
    p.add_argument("--regularizer",type=float,default=.1)
    for k,v in dict(seed=51932,width=128,depth=6,batch=48,steps=10000,interval=500,threads=1).items():
        p.add_argument("--"+k,type=int,default=v)
    return p


if __name__=="__main__":
    p = parser()
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or not 1<=a.threads<=32:
        p.error("Use a new output outside the corpus and a valid thread count")
    torch.set_num_threads(a.threads)
    run(a,tr.load_corpus(a.data,checks.recipe("pretrain"),controls_only=True))
