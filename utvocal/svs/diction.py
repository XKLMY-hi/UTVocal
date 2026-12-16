"""Short, phone-aligned attacks with no speaker or reference-waveform input.

The onset predictor resolves closure, burst and voicing on a normalized clock.
A written vowel selects the release context. The main model supplies the
following sustained level and timbre. Explicit F0 bypasses both predictors.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import analysis_v2 as ac,acoustic as am,articulation as art
from ..dsp import HOP,SR
from ..joint import sequence as seq
from ..provenance import sha256
from . import training


FORMAT = "utvocal.svs.diction.v1"
NAME = "diction.pt"
PRE,PHONE,POST = 4,24,12
SIZE = PRE+PHONE+POST
NA = ac.BANDS.start-ac.ENV.start
NB = ac.BANDS.stop-ac.BANDS.start
ENV = slice(2,2+NA)
BANDS = slice(ENV.stop,ENV.stop+NB)
FLAT = slice(BANDS.stop,BANDS.stop+4)
C = FLAT.stop
DB = 100./np.log(10.)
INITIALS = art.INITIALS[1:]
VOWELS = tuple("aiueo")


@dataclass(frozen=True)
class Event:
    left: str
    initial: str
    vowel: str
    start: int
    nucleus: int
    end: int
    midi: int

    def __post_init__(self):
        if (not self.start<self.nucleus<self.end or not 0<=self.midi<=127
                or self.initial not in INITIALS or self.vowel not in VOWELS):
            raise ValueError("Invalid consonant and vowel interval")

    @property
    def connected(self):
        return self.left in (*VOWELS,"N")

    def features(self):
        tokens = (seq.symbol(self.left) if self.connected else seq.REST,
                  seq.symbol(self.initial),seq.symbol(self.vowel))
        length = np.log(np.clip((self.nucleus-self.start)/(.07*SR),.25,4.))
        tail = np.log(np.clip((self.end-self.nucleus)/(.28*SR),.25,4.))
        key = np.clip((self.midi-60.)/12.,-2.,2.)
        return tokens,(length,tail,key,float(self.connected))

    def anchors(self):
        u = self.nucleus+min(.084*SR,.42*(self.end-self.nucleus))
        radius = min(.022*SR,.15*(self.end-self.nucleus))
        return u-radius,u+radius

    def times(self):
        return np.r_[self.start+(np.arange(PRE)+.5-PRE)*HOP,
                     self.start+(np.arange(PHONE)+.5)*(self.nucleus-self.start)/PHONE,
                     self.nucleus+(np.arange(POST)+.5)*HOP]

    def positions(self,t):
        mid = self.nucleus
        return np.where(t<self.start,(t-self.start)/HOP,
                        np.where(t<mid,(t-self.start)*PHONE/(mid-self.start),
                                 PHONE+(t-mid)/HOP))+PRE-.5


def events(items,marks):
    _,_,onset,nucleus,finish,joins = am.timeline(items,marks)
    for i,m in enumerate(items):
        if (m.initial in INITIALS and m.nucleus in VOWELS and nucleus[i]>onset[i]
                and finish[i]-nucleus[i]>=4*HOP):
            left = items[i-1].nucleus if i and joins[i-1] else "_"
            yield Event(left,m.initial,m.nucleus,int(onset[i]),int(nucleus[i]),int(finish[i]),m.midi)


def inputs(rows):
    symbols,features = zip(*(r.features() for r in rows))
    return np.asarray(symbols,np.int64),np.asarray(features,np.float32)


@dataclass(frozen=True)
class Structure:
    width: int = 128
    depth: int = 3
    register: bool = False

    def __post_init__(self):
        if (self.width not in (32,64,96,128,192,256) or type(self.depth)!=int
                or not 0<=self.depth<=6 or type(self.register)!=bool):
            raise ValueError("Unknown attack model dimensions")


class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.branches = nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.SiLU(),
                                      nn.Dropout(.14),nn.Linear(2*w,w))

    def forward(self,x):
        return x+.5*self.branches(x)


class AttackModel(nn.Module):
    def __init__(self,structure):
        super().__init__()
        self.structure = structure
        w = structure.width
        self.embedding = nn.Embedding(seq.COUNT,20)
        self.core = nn.Sequential(nn.Linear(64,w),*(Block(w) for _ in range(structure.depth)),
                                  nn.LayerNorm(w),nn.Linear(w,w),nn.SiLU())
        self.head = nn.Linear(w,SIZE*C)

    def forward(self,tokens,features):
        if not self.structure.register:
            features = features*features.new_tensor([1.,1.,0.,1.])
        data = torch.cat([self.embedding(tokens).flatten(1),features],1)
        return self.head(self.core(data)).reshape(-1,SIZE,C)


def pack(p,anchor):
    """Train on levels relative to the following vowel, never the microphone gain."""
    z = np.empty((len(p),C),np.float32)
    z[:,0] = ((p[:,ac.LEVEL]-anchor)*DB/16.).clip(-4.,1.)
    z[:,1] = p[:,ac.STRENGTH]
    z[:,ENV] = p[:,ac.ENV].clip(-1.85,0.)
    z[:,BANDS] = (p[:,ac.BANDS]-p[:,:1]).clip(-1.8,0.)
    z[:,FLAT] = p[:,ac.FLAT]
    return z


def unpack(z,anchor):
    p = np.zeros((len(z),ac.CHANNELS),np.float32)
    p[:,ac.LEVEL] = (anchor+z[:,0].clip(-4.,1.)*(16./DB)).clip(-2.76,-.14)
    p[:,ac.STRENGTH] = z[:,1].clip(0.,1.)
    env = z[:,ENV]
    p[:,ac.ENV] = (env-env.max(-1,keepdims=True)).clip(-ac.LOG_SPAN/5.,0.)
    p[:,ac.BANDS] = z[:,BANDS].clip(-1.8,0.)+p[:,:1]
    p[:,ac.FLAT] = z[:,FLAT].clip(0.,1.)
    return p


def join(original,plan,rows,curves,amount):
    if (curves.shape!=(len(rows),SIZE,C) or not np.isfinite(curves).all()
            or type(amount) not in (int,float) or not 0.<=amount<=1.):
        raise ValueError("One finite normalized attack per written consonant is required")
    if not rows or not amount:
        return original
    t = (np.arange(len(original))+.5)*HOP-plan.lead
    out = original.copy()
    change = np.zeros(len(out),bool)
    keep = np.ones(ac.CHANNELS,bool)
    keep[[ac.PITCH,ac.ACTIVE,ac.ONSET]] = False
    for event,z in zip(rows,curves,strict=True):
        start,mid,end = event.start,event.nucleus,event.end
        # Reserve a vowel center, even on very short syllables.
        fade = min(POST*HOP,.40*(end-mid))
        lead = PRE*HOP if event.connected else 0.
        a,b = np.searchsorted(t,[start-lead,mid+fade])
        u,v = np.searchsorted(t,event.anchors())
        if b<=a or v<=u:
            continue
        ref = np.median(original[u:v,ac.LEVEL])
        if ref*DB < -55.:
            continue
        ids = np.arange(a,b)[plan.on[a:b]]
        if not len(ids):
            continue
        pos = event.positions(t[ids]).clip(0,SIZE-1.)
        j = np.minimum(pos.astype(int),SIZE-2)
        r = (pos-j)[:,None].astype(np.float32)
        target = unpack(z[j]*(1.-r)+z[j+1]*r,ref)
        rise = (t[ids]-start+lead)/lead if lead else np.ones_like(pos)
        w = np.minimum(rise,(mid+fade-t[ids])/fade).clip(0.,1.)
        w = (amount*w*w*(3.-2.*w))[:,None]
        out[np.ix_(ids,keep)] = out[np.ix_(ids,keep)]*(1.-w)+target[:,keep]*w
        change[ids] = True
    if not change.any():
        return original
    bands = out[change,ac.BANDS]
    out[change,ac.BANDS] = bands-np.log(np.exp(10.*bands).sum(1,keepdims=True))/10.+out[change,:1]
    env = out[change,ac.ENV]
    out[change,ac.ENV] = (env-env.max(-1,keepdims=True)).clip(-ac.LOG_SPAN/5.,0.)
    live = (out[change,ac.STRENGTH]>.02)&(out[change,ac.LEVEL]>am.ENERGY_FLOOR)
    out[change,ac.STRENGTH] *= live
    out[change,ac.ACTIVE] = live
    out[change,ac.PITCH] = np.where(live,plan.pitch[change],0.)
    out[1:,ac.ONSET] = np.maximum(np.diff(out[:,ac.BANDS],axis=0),0.).mean(-1)
    return out


@torch.inference_mode()
def apply(net,controls,items,marks,plan,amount):
    rows = list(events(items,marks))
    if not rows:
        return controls
    device = next(net.parameters()).device
    tensors = [torch.as_tensor(x,device=device) for x in inputs(rows)]
    prediction = net(*tensors).cpu().numpy()
    return join(controls,plan,rows,prediction,amount)


def checked(spec,state,meta):
    if (type(spec["amount"]) not in (int,float) or not 0.<spec["amount"]<=1. or
            any(spec[k]!=meta[k] for k in ("data","partition"))):
        raise ValueError("Use the same training corpus and valid consonant gain")
    with torch.random.fork_rng(devices=[]):
        net = AttackModel(Structure(**spec["structure"]))
    net.load_state_dict(state,strict=True)
    if not all(torch.isfinite(v).all() for v in net.parameters()):
        raise ValueError("Nonfinite consonant weights")
    return net.eval().requires_grad_(False)


def selected(folder,amount):
    path = Path(folder)
    doc = json.loads((path/"report.json").read_bytes())
    snap = torch.load(path/NAME,weights_only=True,map_location="cpu")
    proof = snap["proof"]
    winner = min(doc["history"],key=lambda r:r["score"])
    if (doc["sha256"]!=sha256(path/NAME) or snap["format"]!=FORMAT or doc["proof"]!=proof
            or proof["code"]!=training.fingerprint("score") or proof["module"]!=sha256(Path(__file__))
            or snap["validation"]!=winner or winner["step"]!=doc["selected"]
            or doc["history"][-1]["step"]!=proof["steps"]):
        raise ValueError("Require a complete validated consonant run from the same training code")
    spec = dict(structure=proof["structure"],step=winner["step"],score=winner["score"],
                sha256=doc["sha256"],data=proof["data"],partition=proof["partition"],amount=amount)
    return snap["weights"],spec
