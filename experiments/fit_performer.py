"""Predict expression from the musical context on the 87 independent songs.

No negative examples from speech/reclists and no performed phone timing or
observed F0 at inference. All transforms producing targets run off the model
path. The validation unit is a full song, averaged by domain.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict,dataclass
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch.nn import functional as F

from utvocal import acoustic as am,analysis_v2 as ac
from utvocal.dsp import SR,HOP
from utvocal.provenance import sha256
from utvocal.svs import musicianship as mu,precision,score_data as sd,storage,training as tr


@dataclass(frozen=True)
class Utterance:
    role: str
    group: str
    key: str
    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray


def oscillation(t,x):
    """Measure a repeatable within-note component irrespective of initial phase.

    Fit a linear drift together with a sinusoid. A long single slide is poor
    evidence for a periodic rate. Short intervals can vote for zero depth.
    """
    if len(x)<40 or not np.isfinite(x).all() or np.ptp(t)<.19:
        return None
    zero = np.array([0.,0.,0.])
    if np.ptp(t)<.27 or np.std(x)<5.:
        return zero
    u = t-t.mean()
    drift = np.stack((np.ones_like(t),u,u*u),-1)
    rates = np.arange(4.125,7.751,.125)
    phase = 2*np.pi*rates[:,None]*u
    raw = np.stack((np.cos(phase),np.sin(phase)),-1)
    # Orthogonalize over the actual valid observation times.
    q = np.linalg.qr(drift)[0]
    z = raw-q@(q.T@raw)
    signal = x-q@(q.T@x)
    if np.std(signal)<4.:
        return zero
    fit = np.linalg.pinv(z)@signal
    pred = (z@fit[...,None])[...,0]
    errors = np.sum((pred-signal)**2,1)
    i = int(np.argmin(errors))
    explained = 1.-errors[i]/max(1.e-6,signal@signal)
    rate = rates[i]
    if explained<.32 or np.ptp(t)*rate<1.8:
        return zero
    depth = np.linalg.norm(fit[i])
    if depth<8.:
        return zero
    if depth>165.:
        return None
    # Suppress a burst at one end that happens to fit a few harmonics.
    halves = np.array_split(np.arange(len(x)),2)
    if any(signal[g]@pred[i,g]<.18*(pred[i,g]@pred[i,g]) for g in halves):
        return zero
    confidence = np.clip((explained-.30)/.45,0.,1.)
    return np.asarray([min(105.,depth)*confidence/100.,rate-5.6,confidence])


def labels(c,p):
    if p.shape!=(len(c.index),ac.CHANNELS):
        raise ValueError("Different analysis and note grids")
    loud = p[:,ac.LEVEL].astype(float)
    active = c.active & (loud>-1.) & (p[:,ac.STRENGTH]>.80)
    diff = p[:,ac.PITCH].astype(float)-c.base
    good = active & (abs(diff)<450.)
    y = np.zeros((len(loud),4),np.float32)
    weights = np.zeros_like(y)
    y[good,0] = np.clip(diff[good]/100.,-3.,3.)
    weights[:,0] = good
    # Relative phrase intensity on voiced frames only. References are centered
    # independently, so peak normalization and microphone gain cannot be learned.
    def blur(x):
        return gaussian_filter1d(np.asarray(x,float),10.,mode="constant")
    mass = blur(active)
    db = blur(loud*mu.DB*active)/mass.clip(.05)
    m = (mass>.40)&active
    if m.any():
        y[m,1] = np.clip((db[m]-np.median(db[m]))/6.,-2.,2.)
        weights[m,1] = mass[m]
    for i,(start,stop) in enumerate(zip(c.start,c.end,strict=True)):
        if stop-start<.36*SR:
            continue
        idx = (c.index==i)&c.active&(c.age>=.10)&(c.left>=.06)
        ok = idx&good
        if ok.sum()<.65*idx.sum():
            continue
        v = oscillation(c.age[ok],diff[ok])
        if v is None:
            continue
        depth,hz,confidence = v
        span = c.active&(c.index==i)
        y[span,2:] = depth,hz
        weights[span,2] = 1.
        weights[span,3] = confidence*min(1.,depth/.3)
    return y,weights


def edge_prior(c):
    """Soft prior for uncertain first/last F0 at the boundaries of a sung run.

    Apply only to training labels for the pitch center. Connected transitions,
    relative effort and vibrato targets remain unchanged.
    """
    joins = c.start[1:]==c.end[:-1]
    start = np.r_[True,~joins][c.index]
    end = np.r_[~joins,True][c.index]
    rise = np.where(start,np.clip((.150-c.age)/.125,0.,1.),0.)
    fall = np.where(end,np.clip((.150-c.left)/.125,0.,1.),0.)
    return np.maximum(rise,fall)*c.active


def utterances(store,role,edge_shrink=0.):
    if not 0.<=edge_shrink<=1. or (role!="train" and edge_shrink):
        raise ValueError("Use the phrase prior only on training examples")
    for i,row in enumerate(store.rows):
        if row["split"]!=role or row["domain"] not in ("nit","pjs") or not row["notes"]:
            continue
        items = sd.notes(row)
        # Input length, clock and features depend only on written events.
        samples = items[-1].end+SR//5
        c = mu.clock(am.units(items),samples,0)
        n = min(row["frames"],len(c.index))
        p = np.zeros((len(c.index),ac.CHANNELS),np.float32)
        p[:n] = store.recording(i)[1][:n]
        p[n:,ac.LEVEL] = -3.
        y,w = labels(c,p)
        if edge_shrink:
            y[:,0] *= 1.-edge_shrink*edge_prior(c)
        yield Utterance(role,row["domain"],row["key"],c.features,y,w)


def weight_report(rows):
    return {k:dict(songs=len(group),counts=np.sum([np.sum(r.weights>0,0) for r in group],0).tolist())
            for k in sorted({r.group for r in rows}) if (group:=[r for r in rows if r.group==k])}


class Crops:
    def __init__(self,rows,length,device):
        if not rows or any(r.role!="train" for r in rows):
            raise ValueError("Only training songs may supply updates")
        self.length = length
        self.device = device
        flat = []
        self.start,self.count,prob,offset = [],[],[],0
        for r in rows:
            n = len(r.x)
            if n<length:
                raise ValueError("A training song is too short")
            self.start.append(offset)
            self.count.append(n-length+1)
            offset += n
            prob.append(1./sum(g.group==r.group for g in rows))
            flat.append(np.column_stack((r.x,r.y,r.weights)))
        self.p = np.array(prob)/sum(prob)
        self.start,self.count = np.array(self.start),np.array(self.count)
        self.values = torch.as_tensor(np.concatenate(flat),device=device)
        self.indices = torch.arange(length,device=device)

    def batch(self,rng,batch):
        i = rng.choice(len(self.p),size=batch,p=self.p)
        start = self.start[i]+rng.integers(self.count[i])
        z = self.values[torch.as_tensor(start[:,None],device=self.device)+self.indices]
        return z[...,:-8],z[...,-8:-4],z[...,-4:]


def errors(pred,y,w):
    length = w.sum(1)
    mask = length>0.
    def mean(v,weight):
        mass = weight.sum(1)
        return ((v*weight).sum(1)/mass.clamp_min(1.)).sum(0)/(mass>0).sum(0).clamp_min(1.)
    delta = pred-y
    v = F.smooth_l1_loss(pred,y,beta=.28,reduction="none")
    center = ((v*w).sum(1)/length.clamp_min(1.)).sum(0)/mask.sum(0).clamp_min(1.)
    f0,energy,depth,rate = center.unbind(0)
    change = 0.
    for stride in (4,16):
        dw = torch.minimum(w[:,stride:,:2],w[:,:-stride,:2])
        slope = (delta[:,stride:,:2]-delta[:,:-stride,:2]).abs()
        change = change+mean(slope,dw).mean()*.5
    # Adjacent fluctuations in F0 should be produced by an explicit oscillation,
    # not by memorizing the phase of the pitch tracker.
    rough = (pred[:,2:]-2*pred[:,1:-1]+pred[:,:-2]).abs().mean()
    return f0+.32*energy+.40*depth+.045*rate+.19*change+.16*rough


@torch.inference_mode()
def validate(net,rows,device):
    net.eval()
    groups = defaultdict(list)
    if not rows or any(r.role!="valid" for r in rows):
        raise ValueError("Validation uses disjoint full songs")
    for r in rows:
        pred = net(torch.as_tensor(r.x,device=device)[None])[0].cpu().numpy()
        w = r.weights.astype(float)
        delta = np.abs(r.y-pred)
        # Empty targets do not vote. In particular a known octave mismatch
        # can have no in-key pitch labels. The separate full F0 audit retains it.
        avg = np.divide((delta*w).sum(0),w.sum(0),out=np.full(4,np.nan),where=w.sum(0)>0)
        groups[r.group].append(avg)
    means = {k:np.nanmean(v,axis=0) for k,v in groups.items()}
    avg = np.mean(list(means.values()),0)
    if not np.isfinite(avg).all():
        raise ValueError("Incomplete performance validation")
    return dict(score=float(avg@np.asarray([1.,.32,.40,.045])),
                domains={k:v.tolist() for k,v in means.items()},
                pitch=float(avg[0]*100.),energy_db=float(avg[1]*6.),depth_cents=float(avg[2]*100.),
                rate_hz=float(avg[3]))


def run(a):
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or
            a.steps<100 or a.steps>30000 or a.batch<2 or not 128<=a.frames<=640 or
            not 0<a.lr<=.005 or a.seed<0 or a.seed>=2**30):
        raise ValueError("Use a new destination and a bounded independent fit")
    torch.set_num_threads(1)
    tr.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)
    if device.type=="cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    store = tr.load_corpus(a.data,tr.config.Recipe.load(tr.ROOT/"recipes"/"svs_pretrain.json"),controls_only=True)
    train = list(utterances(store,"train",a.edge_shrink))
    valid = list(utterances(store,"valid"))
    if len(train)!=87 or len(valid)!=19 or set(r.key for r in train)&set(r.key for r in valid):
        raise ValueError("Independent complete score partition required")
    draws = Crops(train,a.frames,device)
    structure = mu.Structure(a.width,a.depth,not a.local,a.dropout)
    net = mu.PerformanceModel(structure).to(device)
    opt = precision.adam(net,device,a.lr,(.9,.98))
    from copy import deepcopy
    average = deepcopy(net).requires_grad_(False)
    options = {k:v for k,v in vars(a).items() if k not in ("data","out","device")}
    proof = dict(data=store.sha,partition=storage.digest(storage.lineage(store.meta)),
                 options=options,device=tr.environment(device),code=tr.fingerprint("score"),
                 trainer=sha256(Path(__file__)),module=sha256(Path(mu.__file__)))
    result = dict(proof=proof,structure=asdict(structure),training=weight_report(train),
                  validation=weight_report(valid),history=[],parameters=precision.parameters(net))
    a.out.mkdir(parents=True,exist_ok=False)
    print("starting",options,result["parameters"],result["training"],result["validation"],flush=True)
    start = time.perf_counter()
    best = np.inf
    for i in range(a.steps+1):
        if i:
            net.train()
            rate = a.lr*min(1.,i/125.)*(.55+.45*np.cos(np.pi*i/a.steps))
            opt.param_groups[0]["lr"] = float(rate)
            opt.zero_grad(set_to_none=True)
            x,y,w = draws.batch(rng,a.batch)
            loss = errors(net(x),y,w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            precision.ema(average,net,i)
        if i%100 and i!=a.steps:
            continue
        row = validate(average,valid,device)
        row.update(step=i,elapsed_s=time.perf_counter()-start)
        result["history"].append(row)
        if i and row["score"]<best:
            best = row["score"]
            result["selected"] = i
            snapshot = dict(format=mu.FORMAT,structure=asdict(structure),proof=proof,step=i,
                            weights=tr.cpu_state(average.state_dict()),validation=row)
            tr.atomic(a.out/"performance.pt",snapshot,binary=True)
            result["sha256"] = sha256(a.out/"performance.pt")
        print("valid",i,*(round(row[k],4) for k in
              ("score","pitch","energy_db","depth_cents","rate_hz","elapsed_s")),
              result.get("selected"),flush=True)
        tr.atomic(a.out/"report.json",result)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--depth",type=int,default=4)
    p.add_argument("--local",action="store_true")
    p.add_argument("--dropout",type=float,default=.22)
    p.add_argument("--edge-shrink",type=float,default=0.,
                   help="Shrink uncertain phrase-edge training targets toward the written pitch")
    p.add_argument("--seed",type=int,default=46019)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--frames",type=int,default=384)
    p.add_argument("--lr",type=float,default=.001)
    run(p.parse_args())
