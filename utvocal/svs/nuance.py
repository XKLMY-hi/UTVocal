"""Conditional flow for sub-note fluctuations of effort, resonance and brightness.

The preview supplies a dimensionless vibrato driver, never a performed F0.
The editable absolute pitch curve is not an argument to this module. A shared
stochastic residual is generated for all spectrum channels. Its slow component
and vowel mean are removed before applying it to sustained, voiced interiors.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn
from torch.nn import functional as F

from .. import acoustic as am,analysis_v2 as ac
from ..dsp import HOP
from ..joint import tract as tr
from ..provenance import sha256
from . import training
from .wave import Temporal


FORMAT = "utvocal.svs.nuance.v1"
NAME = "nuance.pt"
CONTROL = "vibrato_driver"
N = len(ac.KNOTS)
SHAPE = slice(1,N+1)
BAND = slice(SHAPE.stop,SHAPE.stop+6)
C = BAND.stop
COLOR = tr.K+2+N
SIGMA = np.array([1.]+[2.2]*N+[2.3]*6,np.float32)
PAD = 12
HOLD = 64
GAINS = ("energy","shape","joint")


def condition(vowel,midi,envelope):
    """One fixed color and written register per event, no instantaneous pitch."""
    index = tr.VOWELS.index(vowel)
    level = np.clip((midi-60.)/12.,-2.,2.)
    spectrum = np.asarray(envelope,dtype=float)
    if spectrum.shape!=(N,) or not np.isfinite(spectrum).all():
        raise ValueError("Expected one finite vowel color")
    color = ((spectrum-spectrum.mean())/.33).clip(-3.,3.)
    return np.concatenate((np.eye(tr.K)[index],[level,abs(level)],color)).astype(np.float32)


def driver(proposed,center):
    """The host can edit F0 independently after this preview pass."""
    proposal,middle = np.asarray(proposed,float),np.asarray(center,float)
    if (proposal.ndim!=1 or proposal.shape!=middle.shape or
            not np.isfinite(proposal).all() or not np.isfinite(middle).all()):
        raise ValueError("Use the independent score preview and its center")
    return np.clip((proposal-middle)/70.,-2.,2.).astype(np.float32)


def read(state,length):
    track = state.get(CONTROL)
    if (not isinstance(track,list) or len(track)!=length or
            any(type(x) not in (float,int) or not -2.<=x<=2. for x in track)):
        raise ValueError("Keep a finite aligned vibrato driver in the preview")
    return np.asarray(track,np.float32)


def kernel():
    """Fixed prior bandwidth, normalized for unit variance away from boundaries."""
    t = np.arange(-20,21,dtype=float)
    def blur(s):
        w = np.exp(-.5*(t/s)**2)
        return w/w.sum()
    h = .36*blur(1.3)+.64*blur(4.)-blur(12.)
    return torch.tensor(h/np.linalg.norm(h),dtype=torch.float32)


@dataclass(frozen=True)
class Structure:
    width: int = 128
    depth: int = 6
    coupled: bool = True
    colored: bool = True

    def __post_init__(self):
        if (type(self.width)!=int or self.width not in (32,64,96,128,160,192,256)
                or type(self.depth)!=int or not 1<=self.depth<=10
                or not all(type(x)==bool for x in (self.coupled,self.colored))):
            raise ValueError("Unsupported modulation architecture")


class Motion(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec = spec
        w = spec.width
        self.register_buffer("noise",kernel()[None,None],persistent=False)
        self.context = nn.Sequential(nn.Linear(COLOR,w),nn.SiLU(),nn.Linear(w,w))
        self.time = nn.Sequential(nn.Linear(5,w),nn.SiLU(),nn.Linear(w,w))
        self.stem = nn.Linear(C+3,w)
        self.blocks = nn.Sequential(*(Temporal(w,2*w,(1,2,4,1,2)[i%5],1./np.sqrt(spec.depth))
                                      for i in range(spec.depth)))
        self.head = nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,C))
        nn.init.normal_(self.head[-1].weight,std=.008)
        nn.init.zeros_(self.head[-1].bias)

    def latent(self,guide,generator):
        batch,length = guide.shape
        pad = self.noise.shape[-1]-1 if self.spec.colored else 0
        z = torch.randn((batch*C,1,length+pad),device=guide.device,generator=generator)
        if pad:
            z = F.conv1d(z,self.noise)
        return z.reshape(batch,C,length).transpose(1,2)

    def forward(self,z,t,color,guide):
        if not self.spec.coupled:
            guide = torch.zeros_like(guide)
        slope = F.pad(guide[:,2:]-guide[:,:-2],(1,1))
        inputs = torch.stack((guide,slope*2.,guide.square()),-1)
        phase = t*torch.pi
        x = torch.cat((t,phase.sin(),phase.cos(),(2*phase).sin(),(2*phase).cos()),-1)
        h = self.stem(torch.cat((z,inputs),-1))+self.context(color)+self.time(x)
        return self.head(self.blocks(h)).float()

    @torch.no_grad()
    def sample(self,color,guide,generator,steps):
        if type(steps)!=int or not 1<=steps<=16:
            raise ValueError("Use 1-16 integration steps")
        z = self.latent(guide,generator)
        for i in range(steps):
            t = guide.new_full((len(z),1,1),i/steps)
            z = z+self(z,t,color,guide)/steps
        return z.clamp(-4.,4.)


def region(original,items,marks,lead):
    """Pack eligible vowel interiors with independent collars at note boundaries."""
    _,_,_,nuclei,finish,_ = am.timeline(items,marks)
    times = (np.arange(len(original))+.5)*HOP-lead
    for item,left,right in zip(items,nuclei,finish,strict=True):
        if item.nucleus not in tr.VOWELS:
            continue
        a,b = times.searchsorted([left,right])
        if b-a<12:
            continue
        # At full strength after 35 ms. Leave unvoiced onsets alone.
        ramp = np.minimum(times[a:b]-left,right-times[a:b])/(7.*HOP)
        strength = original[a:b,ac.STRENGTH]
        u = np.minimum(ramp,(strength-.65)/.28).clip(0.,1.)
        w = u*u*(3.-2.*u)*original[a:b,ac.ACTIVE]
        if w.sum()<5.:
            continue
        env = np.average(original[a:b,ac.ENV],axis=0,weights=w)
        yield a,b,condition(item.nucleus,item.midi,env),w.astype(np.float32)


def contour(raw,taper):
    if (raw.ndim!=2 or raw.shape!=(len(taper),C) or not np.isfinite(raw).all()
            or not np.isfinite(taper).all() or np.any((taper<0.)|(taper>1.)) or taper.sum()<=0):
        raise ValueError("Expected a finite change and a positive taper for a vowel")
    # Keep the pitch and gain anchors. Remove drift and very fast fluctuations.
    y = (gaussian_filter1d(raw,.75,axis=0,mode="nearest")
         -gaussian_filter1d(raw,18.,axis=0,mode="nearest"))
    y = y.clip(-3.,3.)
    y[:,SHAPE] -= y[:,SHAPE].mean(1,keepdims=True)
    y -= np.average(y,axis=0,weights=taper)
    # Constant attenuation per family preserves the mean, even at saturation.
    for k in (slice(0,1),SHAPE,BAND):
        y[:,k] /= max(1.,float(abs(y[:,k]).max())/3.)
    return y*taper[:,None]*SIGMA/tr.DB


def transform(original,delta,amount,gain):
    if (type(amount) not in (float,int) or not 0.<=amount<=1.5 or gain not in GAINS
            or delta.shape!=(len(original),C) or not np.isfinite(delta).all()):
        raise ValueError("Expected a supported sub-note motion strength")
    if not amount:
        return original
    mask = np.any(delta!=0.,axis=1)&(original[:,ac.ACTIVE]>0.)
    if not mask.any():
        return original
    x = delta[mask]*amount
    out = original.copy()
    if gain!="shape":
        level = original[mask,ac.LEVEL]
        target = np.minimum(level+x[:,0],np.maximum(level,-.12))
        shift = target-level
        out[mask,ac.LEVEL] = target
        out[mask,ac.BANDS] += shift[:,None]
    if gain!="energy":
        env = out[mask,ac.ENV]+x[:,SHAPE]
        out[mask,ac.ENV] = (env-env.max(-1,keepdims=True)).clip(-ac.LOG_SPAN/5.,0.)
        p = out[mask,ac.BANDS]-out[mask,:1]
        p[:,:6] += x[:,BAND]
        out[mask,ac.BANDS] = p-np.log(np.exp(p*10.).sum(1,keepdims=True))/10.+out[mask,:1]
    # Only recompute boundaries incident on a changed frame. Preserve the
    # original rounding of all other controls, including pickup consonants.
    idx = np.flatnonzero(mask[1:]|mask[:-1])+1
    out[idx,ac.ONSET] = np.maximum(out[idx,ac.BANDS]-out[idx-1,ac.BANDS],0.).mean(-1)
    return out


@torch.inference_mode()
def apply(net,spec,controls,items,marks,lead,drive,seed):
    if type(seed)!=int or not 0<=seed<2**63 or np.shape(drive)!=(len(controls),):
        raise ValueError("Expected one motion driver per frame and an integer seed")
    segments = list(region(controls,items,marks,lead))
    if not segments:
        return controls
    collars = []
    cues = []
    for a,b,value,_ in segments:
        collars.append(np.broadcast_to(value,(b-a+2*PAD,COLOR)))
        cues.append(np.pad(drive[a:b],PAD))
    device = next(net.parameters()).device
    color = torch.as_tensor(np.concatenate(collars),device=device)[None]
    g = torch.as_tensor(np.concatenate(cues),device=device)[None]
    rng = torch.Generator(device=device).manual_seed(seed ^ 8071)
    output = net.sample(color,g,rng,spec["steps"])[0].cpu().numpy()
    delta = np.zeros((len(controls),C),np.float32)
    i = 0
    for a,b,_,w in segments:
        delta[a:b] = contour(output[i+PAD:i+PAD+b-a],w)
        i += b-a+2*PAD
    return transform(controls,delta,spec["amount"],spec["gain"])


def checked(spec,state,meta):
    if (any(spec[k]!=meta[k] for k in ("data","partition")) or spec["gain"] not in GAINS or
            type(spec["amount"]) not in (float,int) or not 0.<spec["amount"]<=1.5 or
            type(spec["steps"])!=int or not 1<=spec["steps"]<=16):
        raise ValueError("Incompatible modulation corpus, mode, strength or step count")
    with torch.random.fork_rng(devices=[]):
        net = Motion(Structure(**spec["structure"]))
    net.load_state_dict(state,strict=True)
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Nonfinite modulation parameters")
    return net.eval().requires_grad_(False)


def selected(folder,amount,gain,steps):
    path = Path(folder)
    doc = json.loads((path/"report.json").read_bytes())
    obj = torch.load(path/NAME,weights_only=True,map_location="cpu")
    proof = obj["proof"]
    best = min(doc["history"],key=lambda m:m["score"])
    if (doc["sha256"]!=sha256(path/NAME) or obj["format"]!=FORMAT or doc["proof"]!=proof
            or proof["code"]!=training.fingerprint("score") or proof["module"]!=sha256(Path(__file__))
            or doc["history"][-1]["step"]!=proof["steps"] or best["step"]!=doc["selected"]
            or obj["validation"]!=best or not np.isfinite(best["score"])):
        raise ValueError("Use a complete validated modulation model from this training code")
    spec = dict(amount=amount,gain=gain,steps=steps,structure=proof["structure"],
                data=proof["data"],partition=proof["partition"],sha256=doc["sha256"],
                step=best["step"],score=best["score"])
    return obj["weights"],spec
