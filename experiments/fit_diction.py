"""Learn phone-aligned relative attacks from the public Japanese training partition.

Only acoustic controls and label boundaries are read. The runtime predictor
operates on score-derived landmarks and supplies no observed durations or F0.
Validation here is on aligned phone intervals. Evaluate actual score singing
separately with a fixed independent classifier and held-out songs.
"""
import argparse
from collections import Counter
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

from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP,SR
from utvocal.provenance import sha256
from utvocal.svs import checks,diction as d,precision,storage,training as tr


BURSTS = {"k":.60,"ky":.60,"t":.75,"p":.79}
FAMILIES = ("nit","pjs","reclist","fixture")


@dataclass(frozen=True)
class Sample:
    domain: str
    role: str
    event: d.Event
    q: np.ndarray


def onset_time(event,frames):
    """Detect a closure-to-burst rise on training recordings only."""
    lo,hi = event.start,event.nucleus
    a = max(2,int(math.ceil((lo+.22*(hi-lo))/HOP-.5)))
    b = min(len(frames)-1,int((hi-.006*SR)/HOP))
    if b-a<3:
        return None
    power = frames[a-2:b+1,ac.BANDS][:,2:9].astype(float)
    level = np.log(np.exp(10.*power).sum(1))/10.
    rise = (level[2:-1]-.5*(level[1:-2]+level[:-3]))*d.DB
    db = level[2:-1]*d.DB
    best = int(np.argmax(rise+.25*db))
    if rise[best]<4. or db[best]<-65.:
        return None
    return (a+best+.5)*HOP


def observe(event,p,warp):
    """Sample a fixed consonant clock, with optional training-only burst alignment."""
    u,v = np.ceil(np.array(event.anchors())/HOP-.5).astype(int)
    anchor = p[max(0,u):v]
    if len(anchor)<2 or np.median(anchor[:,ac.STRENGTH])<.62:
        return None
    level = float(np.median(anchor[:,ac.LEVEL]))
    if level*d.DB < -46.:
        return None
    t = event.times()
    if warp and event.initial in BURSTS:
        rise = onset_time(event,p)
        if rise is not None:
            a,b = event.start,event.nucleus
            middle = a+BURSTS[event.initial]*(b-a)
            t[d.PRE:d.PRE+d.PHONE] = np.interp(t[d.PRE:d.PRE+d.PHONE],[a,middle,b],[a,rise,b])
    x = (t/HOP-.5).clip(0,len(p)-1)
    left = np.minimum(x.astype(int),len(p)-2)
    r = (x-left).astype(np.float32)[:,None]
    values = p[left]*(1.-r)+p[left+1]*r
    return d.pack(values,level)


def collect(store,role,*,warp=False,domains=FAMILIES):
    if role not in ("train","valid") or warp and role!="train":
        raise ValueError("Never shift validation recordings to match a prediction")
    for i,row in enumerate(store.rows):
        domain = row["domain"]
        if row["split"]!=role or domain not in domains or domain not in FAMILIES:
            continue
        phones = row["phones"]
        p = store.recording(i)[1]
        for j,(name,stop,key) in enumerate(phones[:-1]):
            if name not in d.INITIALS:
                continue
            vowel,end,_ = phones[j+1]
            prev,start = phones[j-1][:2] if j else ("_",0)
            if (vowel not in d.VOWELS or not .015*SR<=stop-start<=.32*SR or end-stop<.07*SR):
                continue
            event = d.Event(prev,name,vowel,start,stop,end,key)
            y = observe(event,p,warp)
            if y is not None:
                yield Sample(domain,role,event,y)


class Data:
    def __init__(self,rows,device):
        if not rows or len(set(x.role for x in rows))!=1:
            raise ValueError("Use distinct, nonempty training and validation groups")
        self.device,self.role = device,rows[0].role
        self.labels = np.array([d.INITIALS.index(x.event.initial) for x in rows],np.int64)
        self.families = np.array([x.domain for x in rows])
        # Equal domain probability. Within a domain balance frequent and
        # infrequent phones by a square root, so singletons remain rare.
        prob = np.zeros(len(rows))
        self.coverage = {}
        # Persist plain str keys. np.str_ would require a NumPy pickle global
        # in the validation summary inside the weights-only checkpoint.
        for name in sorted(set(self.families.tolist())):
            use = self.families==name
            n = np.bincount(self.labels[use],minlength=len(d.INITIALS))
            self.coverage[name] = dict(total=int(n.sum()),by_phone=dict(zip(d.INITIALS,n.tolist())))
            weight = 1./np.sqrt(n[self.labels[use]])
            prob[use] = weight/weight.sum()
        self.prob = prob/prob.sum()
        tokens,features = d.inputs([x.event for x in rows])
        self.tensors = tuple(torch.as_tensor(x,device=device) for x in
                             (tokens,features,np.stack([x.q for x in rows]),self.labels))

    def draw(self,rng,n):
        if self.role!="train":
            raise ValueError("Validation cannot supply optimization samples")
        ids = rng.choice(len(self.prob),n,p=self.prob)
        j = torch.as_tensor(ids,device=self.device)
        return tuple(t.index_select(0,j) for t in self.tensors)


def robust(x):
    return (x.square()+.03**2).sqrt()-.03


def errors(z,y):
    diff = z-y
    # Ignore very quiet shapes but keep supervising closure levels and voicing.
    live = ((y[...,0]+2.6)/1.2).clamp(.1,1.)
    edge = diff[:,2:]-diff[:,:-2]
    level = robust(diff[...,0]).mean(1)
    strength = robust(diff[...,1]).mean(1)
    envelope = (live*robust(diff[...,d.ENV]).mean(-1)).mean(1)
    band = (live*robust(diff[...,d.BANDS]).mean(-1)).mean(1)
    flat = (live*robust(diff[...,d.FLAT]).mean(-1)).mean(1)
    dynamics = (robust(edge[...,:2]).mean((1,2))+robust(edge[...,d.BANDS]).mean((1,2)))
    return torch.stack((level,strength,envelope,band,flat,dynamics),1)


class Metric(nn.Module):
    """Optional train-only phonetic objective, unrelated to the external audio probe."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(d.C,64,5,padding=2),nn.GELU(),
                                    nn.Conv1d(64,96,5,padding=2),nn.GELU(),nn.AvgPool1d(2),
                                    nn.Conv1d(96,96,5,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(4),
                                    nn.Flatten(),nn.Dropout(.2),nn.Linear(96*4,len(d.INITIALS)))

    def forward(self,y):
        return self.layers(y.transpose(1,2))


def teacher(dataset,steps,device,rng):
    net = Metric().to(device)
    optim = torch.optim.AdamW(net.parameters(),lr=.0015)
    for _ in range(steps):
        _,_,y,row = dataset.draw(rng,96)
        # Spectral noise and gain jitter discourage a global singer shortcut.
        x = y+.04*torch.randn_like(y)
        x[:,:,0] += .1*torch.randn_like(y[:,:1,0])
        optim.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x),row,label_smoothing=.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optim.step()
    return net.requires_grad_(False).eval()


@torch.inference_mode()
def evaluate(net,data,weights):
    if data.role!="valid":
        raise ValueError("Score every held-out aligned CV")
    rows = []
    net.eval()
    for start in range(0,len(data.prob),128):
        t,x,y,_ = (a[start:start+128] for a in data.tensors)
        rows.append(errors(net(t,x),y))
    matrix = torch.cat(rows).cpu().numpy()
    domains = {}
    for k in data.coverage:
        use = data.families==k
        avg = matrix[use].mean(0)
        per_phone = np.stack([matrix[use&(data.labels==j)].mean(0) for j in
                              np.unique(data.labels[use])]).mean(0)
        balanced = (avg+per_phone)/2.
        domains[k] = dict(score=float(balanced@weights),level_db=float(avg[0]*16.),
                          voicing=float(avg[1]),envelope_db=float(avg[2]*d.DB),
                          bands_db=float(avg[3]*d.DB),change=float(avg[5]))
    score = float(np.mean([z["score"] for z in domains.values()]))
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite validation")
    return dict(score=score,domains=domains)


def run(a,store):
    if (not 1<=a.steps<=60000 or not 1<=a.interval<=a.steps or not 1<=a.batch<=256
            or not 0.<=a.metric<=.5 or not 1<=a.teacher_steps<=10000):
        raise ValueError("Invalid training budget")
    device = torch.device(a.device)
    structure = d.Structure(a.width,a.depth,a.register)
    tic = time.perf_counter()
    tr.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    allowed = ("nit","pjs") if a.singing_only else FAMILIES
    train = Data(list(collect(store,"train",warp=a.align,domains=allowed)),device)
    valid = Data(list(collect(store,"valid")),device)
    net = d.AttackModel(structure).to(device)
    with torch.no_grad():
        net.head.bias.copy_(train.tensors[2].mean(0).flatten())
    avg = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    weights = np.array([.22,.22,.19,.19,.06,.12],np.float32)
    scale = torch.tensor(weights,device=device)
    options = dict(steps=a.steps,seed=a.seed,batch=a.batch,align=a.align,metric=a.metric,interval=a.interval,
                   teacher_steps=a.teacher_steps,singing_only=a.singing_only)
    proof = dict(options,data=store.sha,partition=storage.digest(storage.lineage(store.meta)),
                 structure=asdict(structure),module=sha256(Path(d.__file__)),script=sha256(Path(__file__)),
                 code=tr.fingerprint("score"),device=tr.environment(device))
    coverage = dict(train=train.coverage,valid=valid.coverage)
    print("training CVs",len(train.prob),"validation",len(valid.prob),"weights",precision.parameters(net),flush=True)
    judge = teacher(train,a.teacher_steps,device,np.random.default_rng(a.seed+47)) if a.metric else None
    history = []
    winner = None
    for i in range(1,a.steps+1):
        rate = .002*min(1.,i/80.)*(.1+.9*(.5+.5*math.cos(math.pi*i/a.steps)))
        opt.param_groups[0]["lr"] = rate
        t,x,y,row = train.draw(rng,a.batch)
        opt.zero_grad(set_to_none=True)
        z = net(t,x)
        loss = (errors(z,y)@scale).mean()
        if judge is not None:
            cls = F.cross_entropy(judge(z+.025*torch.randn_like(z)),row)
            loss = loss+a.metric*cls
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        precision.ema(avg,net,i)
        if i%a.interval==0 or i==a.steps:
            metrics = dict(step=i,**evaluate(avg,valid,weights))
            history.append(metrics)
            if winner is None or metrics["score"]<winner["score"]:
                winner = metrics
                choice = dict(format=d.FORMAT,proof=proof,validation=metrics,
                              weights=tr.cpu_state(avg.state_dict()))
            print(i,"validation",round(metrics["score"],6),"best",winner["step"],
                  round(time.perf_counter()-tic,1),"s",flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    tr.atomic(a.out/d.NAME,choice,binary=True)
    reloaded = torch.load(a.out/d.NAME,map_location="cpu",weights_only=True)
    if reloaded["proof"]!=proof or reloaded["validation"]!=winner:
        raise ValueError("Consonant snapshot failed its weights-only round trip")
    tr.atomic(a.out/"report.json",dict(proof=proof,sha256=sha256(a.out/d.NAME),
              selected=winner["step"],coverage=coverage,history=history,seconds=time.perf_counter()-tic))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--align",action="store_true")
    p.add_argument("--register",action="store_true")
    p.add_argument("--singing-only",action="store_true")
    p.add_argument("--metric",type=float,default=0.)
    for k,v in dict(seed=71037,width=128,depth=3,steps=3000,batch=96,interval=200,teacher_steps=800,threads=1).items():
        p.add_argument("--"+k.replace("_","-"),type=int,default=v)
    return p


if __name__=="__main__":
    p = parser()
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or not 1<=a.threads<=32:
        p.error("Use a new output outside the corpus and a valid thread count")
    torch.set_num_threads(a.threads)
    run(a,tr.load_corpus(a.data,checks.recipe("pretrain"),controls_only=True))
