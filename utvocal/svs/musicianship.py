"""Score-only connected phrasing, pitch center, sustain motion and vocal effort.

The vibrato target is a depth and rate, never an observed phase. Timing and
hand-edited absolute pitch still belong to the host. No reference audio,
speaker index or key is an input to the performance network.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn

from .. import tuning
from ..dsp import HOP,SR
from ..score import pitch_plan


FORMAT = "utvocal.svs.performance.v1"
HZ = SR/HOP
DB = 100./math.log(10.)


@dataclass(frozen=True)
class Clock:
    index: np.ndarray
    start: np.ndarray
    end: np.ndarray
    active: np.ndarray
    age: np.ndarray
    left: np.ndarray
    base: np.ndarray
    features: np.ndarray


def clock(units,samples,lead):
    local,on = tuning.design(units,samples,lead)
    base = pitch_plan(units,samples,lead,vibrato=False)
    t = (np.arange(len(local))+.5)*HOP-lead
    start = np.asarray([u.note.start for u in units])
    end = np.asarray([u.note.end for u in units])
    key = np.asarray([u.note.midi for u in units],float)
    k = np.maximum(0,np.searchsorted(start,t,side="right")-1)
    i = np.arange(len(units))
    joins = start[1:]==end[:-1]
    first = np.maximum.accumulate(np.where(np.r_[False,joins],0,i))
    last = np.minimum.accumulate(np.where(np.r_[joins,False],len(units)-1,i)[::-1])[::-1]
    dur = (end-start)/SR
    age,left = np.maximum(t-start[k],0.)/SR,np.maximum(end[k]-t,0.)/SR
    x = [np.tanh(age),np.tanh(left),np.minimum(1.,age/.18),np.minimum(1.,left/.18)]
    for distance in ((t-start[first[k]])/SR,(end[last[k]]-t)/SR):
        d = np.maximum(0.,distance)
        x.extend((np.exp(-d/.18),np.exp(-d/.7),np.tanh(d/3.)))
    position = (t-start[first[k]])/np.maximum(1.,end[last[k]]-start[first[k]])
    x.extend((position,4.*position*(1.-position)))
    for offset in (-3,-2,-1,1,2,3):
        j = (i+offset).clip(first,last)
        diff = ((key-key[j])/6.).clip(-2.,2.)
        ratio = np.log(dur/dur[j]).clip(-2.,2.)
        x.extend(((j!=i)[k],diff[k],abs(diff[k]),ratio[k]))
    context = np.where(on[:,None],np.column_stack(x),0.).astype(np.float32)
    return Clock(k,start,end,on,age,left,base,np.column_stack((local,context)))


EXTRA = 36


@dataclass(frozen=True)
class Structure:
    width: int = 64
    depth: int = 4
    context: bool = True
    dropout: float = .22

    def __post_init__(self):
        if (self.width not in (32,48,64,80,96,128) or not 0<=self.depth<=8
                or type(self.context)!=bool or not 0.<=self.dropout<.7):
            raise ValueError("Invalid performance architecture")


class Block(nn.Module):
    def __init__(self,w,dilation,drop):
        super().__init__()
        self.norm = nn.LayerNorm(w)
        self.time = nn.Conv1d(w,w,5,padding=dilation*2,dilation=dilation,groups=w)
        self.mix = nn.Sequential(nn.Linear(w,2*w),nn.SiLU(),nn.Linear(2*w,w))
        self.drop = nn.Dropout1d(drop)

    def forward(self,x):
        z = self.time(self.norm(x).transpose(1,2)).transpose(1,2)
        return x+.5*self.drop(self.mix(z).transpose(1,2)).transpose(1,2)


class PerformanceModel(nn.Module):
    def __init__(self,structure):
        super().__init__()
        self.structure = structure
        w = structure.width
        n = tuning.CHANNELS+(EXTRA if structure.context else 0)
        self.input = nn.Linear(n,w)
        self.layers = nn.Sequential(*(Block(w,(1,3,9,27)[i%4],structure.dropout)
                                      for i in range(structure.depth)))
        self.head = nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,4))
        nn.init.normal_(self.head[-1].weight,std=.006)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,x):
        h = self.input(x[...,:self.input.in_features])
        return self.head(self.layers(h))


def sustain(c,output):
    """Integrate a bounded rate trajectory. Center each note's offset separately."""
    if output.shape!=(len(c.base),4) or not np.isfinite(output).all():
        raise ValueError("Invalid score performance")
    # Share only a carrier rate across a note. Its amplitude can still change.
    v = np.zeros(len(c.index),np.float64)
    bounds = np.searchsorted(c.index,np.arange(len(c.start)+1))
    for i,(a,b) in enumerate(zip(c.start,c.end,strict=True)):
        if b-a<.36*SR:
            continue
        idx = np.flatnonzero(c.active[bounds[i]:bounds[i+1]])+bounds[i]
        if not len(idx):
            continue
        t,left = c.age[idx],c.left[idx]
        rate = gaussian_filter1d(output[idx,3].astype(float),16.,mode="nearest")
        hz = (5.6+rate).clip(4.15,7.6)
        phase = np.cumsum(hz)/HZ
        voice = np.sin(2.*np.pi*(phase+(i*.61803398875)%1.))
        rise = np.minimum(((t-.09)/.15).clip(0.,1.),(left/.09).clip(0.,1.))
        taper = rise*rise*(3.-2.*rise)
        amount = gaussian_filter1d(output[idx,2].astype(float),9.,mode="nearest").clip(0.,1.05)
        weight = taper*amount
        # The carrier cannot move a note's mean even on short sustains.
        delta = weight*(voice-weight@voice/max(1.e-7,weight.sum()))
        v[idx] = 100.*delta/max(1.,abs(delta).max(initial=0.))
    return v


def motion(c,raw,amount):
    if type(amount) not in (float,int) or not math.isfinite(amount) or not 0<=amount<=1.:
        raise ValueError("Select sustain motion between 0 and 1")
    contour = raw[:,0].astype(float)*100.
    if amount:
        contour += amount*sustain(c,raw)
    return tuning.apply_correction(c.base,contour,c.active)


class Performer:
    def __init__(self,network,device,*,amount=1.):
        self.device = torch.device(device)
        self.network = network.eval().requires_grad_(False).to(self.device)
        self.amount = amount

    @torch.inference_mode()
    def plan(self,units,samples,lead):
        frame = clock(units,samples,lead)
        x = torch.as_tensor(frame.features,device=self.device)
        value = self.network(x[None])[0].float().cpu().numpy()
        return frame,value

    def predict(self,units,samples,lead):
        c,p = self.plan(units,samples,lead)
        return motion(c,p,self.amount)
