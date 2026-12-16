"""Fit the final-vowel effort and brightness from independent Japanese scores.

A score-only front end and a 48 kHz decoder remain frozen. The training
records supply relative acoustic targets, never timing or F0 conditions.
For each song the two renderer inputs use a population voice and a voice
made from different training recordings of that singer. They share one
network prediction and count as a single target.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict,dataclass
import math
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import render_motion as render
from utvocal import analysis_v2 as ac,articulation as art,japanese,score
from utvocal.dsp import SR,HOP,FFT
from utvocal.joint.profile import Profile
from utvocal.provenance import sha256
from utvocal.svs import accent,artifact,checks,ending as en,nuance as nu,precision
from utvocal.svs import runtime,score_data as sd,storage,training as tr,wave


DOMAINS = ("nit","pjs")
T = 64
PRE = 56
MOMENTS = np.array([0.,.2,.4,.6,.8,.94])


def sheet(items):
    notes = []
    for m in items:
        key = "n" if m.nucleus=="N" else m.initial+m.nucleus
        notes.append(score.Note(japanese.KANA[key],m.midi,m.start,m.end))
    s = score.Score(tuple(notes),items[-1].end+SR//4)
    if tuple(art.from_score(s))!=items:
        raise ValueError("Mora or clock changed in the score conversion")
    return s


def profiles(store,engine):
    banks = {}
    slots = {}
    for sp in DOMAINS:
        refs = defaultdict(list)
        for i,r in enumerate(store.rows):
            if r["domain"]==sp and r["split"]=="train" and r["notes"]:
                slots[i] = len(slots)%3
                refs[slots[i]].extend(sd.vowels(i,r,store.recording(i)[1]))
        if set(refs)!=set(range(3)):
            raise ValueError("Require disjoint references from the training split")
        for j in range(3):
            chosen = [s for k,vs in refs.items() if k!=j for s in vs]
            if any(slots[s.i]==j or store.rows[s.i]["split"]!="train" for s in chosen):
                raise ValueError("Song in its own support")
            code = sd.codebook(engine.projection.field,chosen)[0]
            coverage = tuple(map(int,np.bincount([s.vowel for s in chosen],minlength=5)))
            banks[sp,j] = Profile(engine.proof["field"],coverage,code)
    return {i:banks[r["domain"],slots.get(i,0)] for i,r in enumerate(store.rows)
            if r["domain"] in DOMAINS and r["notes"]}


@dataclass(frozen=True)
class Record:
    domain: str
    index: int
    x: np.ndarray
    basis: np.ndarray
    kernel: np.ndarray
    expected: np.ndarray
    raw: np.ndarray
    pitch: np.ndarray
    gate: np.ndarray


def measurements(frame):
    high = np.logaddexp.reduce(10.*frame[:,ac.BANDS][:,3:6],1)
    low = np.logaddexp.reduce(10.*frame[:,ac.BANDS][:,:2],1)
    return np.stack((frame[:,ac.LEVEL],(high-low)/10.),-1)*nu.tr.DB


def observe(row,t,frame):
    left = row.end-t
    u = 1.-left/row.span
    width = min(.018*SR,row.span*.15)
    d = (u[None]-MOMENTS[:,None])*(row.span/width)
    kernel = np.exp(-.5*d**2)*((left>0.)&(u>=-.17))
    weights = kernel/kernel.sum(1,keepdims=True).clip(1.e-6)
    if (weights.sum(1)<.999).any():
        return None
    # A reliable starting point is required. Do not exclude weak or noisy tails.
    voice = (frame[:,ac.STRENGTH]>.65)&(frame[:,ac.LEVEL]*nu.tr.DB>-45.)
    if weights[0]@voice<.65:
        return None
    diff = (weights[1:]-weights[:1]).astype(np.float32)
    target = (diff@measurements(frame)).clip(-25.,16.)
    return diff,target.astype(np.float32)


@torch.inference_mode()
def records(store,engine,source,role):
    for i,r in enumerate(store.rows):
        if not (r["split"]==role and r["domain"] in DOMAINS and r["notes"]):
            continue
        items = sd.notes(r)
        s = sheet(items)
        preview = engine.preview(s)
        ms = engine.timing.predict(items)
        outputs = []
        for bank in (None,source[i]):
            engine.set_profile(bank)
            outputs.append(engine.prepare(s,preview))
        lead = preview["lead"]
        raw = np.stack([p.controls for p in outputs])
        pitch = outputs[0].plan.pitch
        if not np.array_equal(pitch,outputs[1].plan.pitch):
            raise ValueError("Voice changed musical plan")
        mask = outputs[0].gate(np.ones(lead+s.samples,np.float32))
        # All model inputs are already fixed when the observation is read.
        real = store.recording(i)[1]
        for event in en.windows(items,ms):
            start = round((event.end+lead)/HOP)-PRE
            ids = start+np.arange(T)
            t = (ids+.5)*HOP-lead
            labels = (t//HOP).astype(int)
            if (labels[0]<0 or labels[-1]>=len(real) or ids[0]<0 or
                    (ids[-1]+1)*HOP>len(mask)):
                continue
            values = observe(event,t,real[labels])
            if values is None:
                continue
            kernel,target = values
            gate = mask[start*HOP:(start+T)*HOP]
            yield Record(r["domain"],i,event.features,event.basis(t),kernel,target,raw[:,ids],
                         pitch[ids,None],gate)


class Study:
    def __init__(self,items,device,role):
        self.role,self.device = role,device
        self.indices = {e.index for e in items}
        self.groups = {k:np.array([i for i,e in enumerate(items) if e.domain==k]) for k in DOMAINS}
        self.counts = {k:dict(songs=len({items[i].index for i in ids}),events=len(ids))
                       for k,ids in self.groups.items()}
        if any(not len(ids) for ids in self.groups.values()):
            raise ValueError("Incomplete release panel")
        def stack(key):
            return torch.as_tensor(np.stack([getattr(e,key) for e in items]),device=device,dtype=torch.float32)
        self.tensors = tuple(stack(k) for k in ("x","basis","kernel","expected","raw","pitch","gate"))

    def get(self,idx,which):
        a,b,c,d,e,f,g = self.tensors
        return a[idx],b[idx],c[idx],d[idx],e[idx,which],f[idx],g[idx]

    def sample(self,rng,n):
        if self.role!="train" or n%2:
            raise ValueError("Use an even number of training examples")
        ids = np.concatenate([rng.choice(group,n//2) for group in self.groups.values()])
        return self.get(ids,rng.integers(2,size=n))


class Simulator(nn.Module):
    def __init__(self,decoder):
        super().__init__()
        if decoder.training or any(p.requires_grad for p in decoder.parameters()):
            raise ValueError("Freeze the decoder for this experiment")
        self.decoder = decoder
        self.front = render.Acoustic()
        self.register_buffer("slope",torch.as_tensor(en.tilt()))
        self.register_buffer("window",torch.hann_window(FFT))

    def controls(self,raw,db):
        """Match ending.apply followed by fixed partial band correction."""
        live = raw[...,ac.ACTIVE:ac.ACTIVE+1]
        shift = db*live/nu.tr.DB
        old = raw[...,:1]
        level = torch.minimum(old+shift[...,:1],old.clamp_min(-.12))
        v = shift[...,1:]*self.slope
        env = raw[...,ac.ENV]+v[...,:nu.N]
        env = (env-env.amax(-1,keepdim=True)).clamp(-ac.LOG_SPAN/5.,0.)
        rel = raw[...,ac.BANDS]-old+F.pad(v[...,nu.N:],(0,6))
        bands = rel-(rel*10.).logsumexp(-1,keepdim=True)/10.+level
        voice = raw[...,ac.STRENGTH:ac.STRENGTH+1]
        weight = ((voice*live-.65)/.30).clamp(0.,1.)*.5
        bands = render.align(bands,env,weight,self.front.basis,self.front.groups)
        onset = torch.cat([raw[:,:1,ac.ONSET:ac.ONSET+1],bands.diff(dim=1).relu().mean(-1,keepdim=True)],1)
        return torch.cat([level,voice,onset,env,bands,raw[...,ac.FLAT.start:]],-1)

    def readout(self,y):
        pad = (FFT-HOP)//2
        frames = F.pad(y,(pad,pad)).unfold(1,FFT,HOP)*self.window
        p = torch.fft.rfft(frames).abs().square()*(2./(FFT*self.window.square().sum()))
        total = p.sum(-1)-.5*(p[...,0]+p[...,-1])
        high = p[...,ac.LIMITS[3]:ac.LIMITS[6]].sum(-1)
        low = p[...,:ac.LIMITS[2]].sum(-1)-.5*p[...,0]
        floor = total*1.e-6+1.e-12
        return torch.stack(((total+1.e-12).log(),(high+floor).log()-(low+floor).log()),-1)*nu.tr.DB/10.

    def compare(self,net,batch,generator,objective):
        x,basis,kernel,real,raw,f0,gate = batch
        knots = net(x)
        y = self.controls(raw,basis@knots)
        if objective=="wave":
            signals = wave.random_sources(y,generator,training=True)
            values = self.readout(self.decoder(y,f0,*signals)*gate)
        elif objective=="control":
            bands = 10.*y[...,ac.BANDS]
            tilt = bands[...,3:6].logsumexp(-1)-bands[...,:2].logsumexp(-1)
            values = torch.stack([y[...,ac.LEVEL],tilt/10.],-1)*nu.tr.DB
        else:
            raise ValueError("Unknown objective")
        return (kernel@values).clamp(-25.,16.)-real,knots


def cost(error):
    # Targets are relative dB. Square a small group bias term in addition to
    # a robust paired distance, so a very early fade does not dominate.
    weights = error.new_tensor([1.,.5])
    return (weights*(F.smooth_l1_loss(error,torch.zeros_like(error),beta=2.,reduction="none").mean(0)
                     +.035*error.mean(0).square())).mean()


@torch.no_grad()
def evaluate(sim,net,data):
    if data.role!="valid":
        raise ValueError("Use validation songs for selection")
    groups = {}
    net.eval()
    g = precision.generator(data.device,3211,0,19)
    for name,idx in data.groups.items():
        for k,profile in enumerate(("average","independent")):
            errors = []
            for i in range(0,len(idx),16):
                err,_ = sim.compare(net,data.get(idx[i:i+16],k),g,"wave")
                errors.append(err)
            e = torch.cat(errors)
            groups[name+"/"+profile] = dict(n=len(idx),score=cost(e).item(),
                db=e.abs().mean((0,1)).cpu().tolist(),bias=e.mean(0).cpu().tolist())
    loss = float(np.mean([v["score"] for v in groups.values()]))
    if not math.isfinite(loss):
        raise FloatingPointError("Invalid ending metric")
    return dict(score=loss,groups=groups)


def run(a,store):
    if (not 1<=a.interval<=a.steps<=25000 or not 2<=a.batch<=128 or a.batch%2 or
            not 0.<a.rate<=.1 or not 0.<=a.decay<10.):
        raise ValueError("Invalid release fitting options")
    tr.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)
    tic = time.perf_counter()
    engine = runtime.Engine(a.model,device=a.device)
    meta = engine.metadata
    if (store.sha!=meta["data"] or meta["partition"]!=storage.digest(storage.lineage(store.meta))
            or engine.release is not None or engine.motion is not None or engine.accent is None
            or engine.balance!="partial" or engine.attacks is None or engine.performance is None):
        raise ValueError("Expected the frozen score, accent, timing and waveform stages from this corpus")
    sim = Simulator(engine.wave).to(device)
    banks = profiles(store,engine)
    train = Study(list(records(store,engine,banks,"train")),device,"train")
    valid = Study(list(records(store,engine,banks,"valid")),device,"valid")
    if train.indices&valid.indices:
        raise ValueError("Repeated query recording")
    spec = en.Structure(a.width)
    net = en.Release(spec).to(device)
    opt = precision.adam(net,device,a.rate,(.9,.98))
    avg = deepcopy(net).eval().requires_grad_(False)
    proof = dict(context=en.context(meta),model=sha256(a.model/artifact.MANIFEST),wave=meta["selection"]["wave"],
                 objective=a.objective,seed=a.seed,batch=a.batch,steps=a.steps,interval=a.interval,
                 structure=asdict(spec),rate=a.rate,decay=a.decay,device=tr.environment(device),
                 code=tr.fingerprint("wave"),script=sha256(Path(__file__)),module=sha256(Path(en.__file__)),
                 accent=sha256(Path(accent.__file__)),transform=sha256(Path(nu.__file__)),
                 render=sha256(Path(render.__file__)),runtime=sha256(Path(runtime.__file__)))
    covers = dict(train=train.counts,valid=valid.counts)
    print("coverage",covers,"parameters",precision.parameters(net),"seconds",round(time.perf_counter()-tic,2),flush=True)
    baseline = evaluate(sim,avg,valid)
    print("baseline",baseline["score"],flush=True)
    best,history = None,[]
    timer = time.perf_counter()
    for step in range(1,a.steps+1):
        opt.param_groups[0]["lr"] = a.rate*(.55+.45*math.cos(math.pi*step/a.steps))
        opt.zero_grad(set_to_none=True)
        batch = train.sample(rng,a.batch)
        e,y = sim.compare(net,batch,precision.generator(device,a.seed,step,93),a.objective)
        loss = .5*(cost(e[:a.batch//2])+cost(e[a.batch//2:]))
        loss = loss+a.decay*((y/12.).square().mean()+.5*(y.diff(dim=1)/12.).square().mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
        opt.step()
        precision.ema(avg,net,step)
        if step%a.interval==0 or step==a.steps:
            tr.sync(device)
            elapsed = time.perf_counter()-timer
            row = dict(step=step,**evaluate(sim,avg,valid))
            history.append(row)
            if best is None or row["score"]<best["score"]:
                if best is None:
                    a.out.mkdir(parents=True,exist_ok=False)
                best = row
                tr.atomic(a.out/en.NAME,dict(format=en.FORMAT,proof=proof,validation=best,
                          weights=tr.cpu_state(avg.state_dict())),binary=True)
            tr.atomic(a.out/"report.json",dict(proof=proof,coverage=covers,history=history,baseline=baseline,
                      sha256=sha256(a.out/en.NAME),selected=best["step"],seconds=time.perf_counter()-tic))
            print("step",step,"valid",round(row["score"],5),"best",best["step"],"ms",
                  round(1000.*elapsed/((step-1)%a.interval+1),2),flush=True)
            timer = time.perf_counter()
    en.selected(a.out,1.,1.)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--objective",choices=("control","wave"),default="wave")
    p.add_argument("--rate",type=float,default=.009)
    p.add_argument("--decay",type=float,default=.2)
    for k,v in dict(steps=1600,width=0,seed=61420,batch=16,interval=100,threads=1).items():
        p.add_argument("--"+k,type=int,default=v)
    return p


if __name__=="__main__":
    p = parser()
    a = p.parse_args()
    if (a.out.exists() or any(a.out.resolve().is_relative_to(v.resolve()) for v in (a.data,a.model))
            or not 1<=a.threads<=32):
        p.error("Use a new training folder outside the inputs")
    torch.set_num_threads(a.threads)
    run(a,tr.load_corpus(a.data,checks.recipe("pretrain"),controls_only=True))
