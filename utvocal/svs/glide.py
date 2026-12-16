"""Score-conditioned portamento between connected, differently pitched notes.

Predict the lead and tail in milliseconds and a transient bend on each side.
Inputs are relative intervals, note lengths and coarse onset classes. Nothing
here sees the loaded voice, a performance recording, or the editor's F0 edits.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import tuning
from ..dsp import HOP,SR
from ..provenance import sha256
from . import training


FORMAT = "utvocal.svs.glide.v1"
SPAN = .16
FEATURES = 2*5+13
FILE = "glide.pt"


def events(units):
    """Vectorize the two neighbors and their outer context. No absolute key."""
    start,stop,key = np.asarray([(u.note.start,u.note.end,u.note.midi) for u in units]).T
    if (np.any(stop<=start) or np.any(stop[:-1]>start[1:]) or np.any(key<0) or np.any(key>127)):
        raise ValueError("Use positive non-overlapping notes")
    onset = np.asarray([tuning.onset_class(u.note.lyric) for u in units])
    joined = stop[:-1]==start[1:]
    i = np.flatnonzero(joined & (key[1:]!=key[:-1]))
    j = i+1
    length = (stop-start)/SR
    duration = np.column_stack((length[i],length[j]))
    amount = (key[j]-key[i]).astype(float)
    intervals = (amount/6.).clip(-2.,2.)
    before,after = np.r_[False,joined][i],np.r_[joined,False][j]
    old,new = i-before.astype(int),j+after.astype(int)
    x = np.column_stack((intervals,abs(intervals),np.sign(intervals),np.tanh(amount/2.),
                         np.log(duration.clip(.04,2.)/.32),
                         before,after,((key[i]-key[old])/6.).clip(-2.,2.),
                         ((key[new]-key[j])/6.).clip(-2.,2.),
                         np.log((length[old]/length[i]).clip(.2,5.)),
                         np.log((length[new]/length[j]).clip(.2,5.)),
                         np.log((length[i]/length[j]).clip(.2,5.)),
                         np.eye(5)[onset[i]],np.eye(5)[onset[j]]))
    if x.shape!=(len(i),FEATURES):
        raise ValueError("Incorrect transition features")
    return start[j],(key[i]-69)*100.,amount*100.,duration.astype(np.float32),x.astype(np.float32)


@dataclass(frozen=True)
class Structure:
    width: int = 48
    bends: bool = True

    def __post_init__(self):
        if type(self.width)!=int or self.width not in (16,32,48,64,96) or type(self.bends)!=bool:
            raise ValueError("Unknown portamento structure")


class Glide(nn.Module):
    def __init__(self,structure):
        super().__init__()
        w = structure.width
        self.spec = structure
        self.net = nn.Sequential(nn.Linear(FEATURES,w),nn.Tanh(),nn.Dropout(.16),
                                 nn.Linear(w,w),nn.SiLU(),nn.Linear(w,4))
        nn.init.normal_(self.net[-1].weight,std=.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,features,durations):
        raw = self.net(features)
        limits = (durations*.48).clamp(max=SPAN)
        lower = torch.minimum(limits,limits.new_full((),.025))
        width = lower+(limits-lower)*torch.sigmoid(raw[:,:2]-.35)
        bends = 75.*torch.tanh(raw[:,2:]) if self.spec.bends else torch.zeros_like(width)
        return torch.cat((width,bends),1)


def cubic(x):
    return x*x*(3.-2.*x)


def profile(t,change,limits,parameters):
    """Cubic main step with optional compact, slope-continuous approach and overshoot."""
    early,late,pre,post = parameters.split(1,dim=1)
    before,after = limits.split(1,dim=1)
    r = ((t+early)/(early+late)).clamp(0.,1.)
    side = torch.where(t<0.,-t/before,t/after).clamp(0.,1.)
    bump = (4.*side*(1.-side)).square()
    return change[:,None]*cubic(r)+bump*torch.where(t<0.,pre,post)


@torch.inference_mode()
def predict(net,units,lead,center,amount):
    if type(amount) not in (int,float) or not 0.<=amount<=1.:
        raise ValueError("Use a finite legato mix in [0,1]")
    if not amount:
        return center
    times,left,change,durations,x = events(units)
    if not len(times):
        return center
    device = next(net.parameters()).device
    def tensor(v):
        return torch.as_tensor(v,device=device,dtype=torch.float32)
    limits = np.minimum(durations*.48,SPAN)
    parameters = net(tensor(x),tensor(durations))
    radius = int(np.ceil(SPAN*SR/HOP))+1
    ids = (np.floor((times+lead)/HOP).astype(int)[:,None]+np.arange(-radius,radius))
    t = ((ids+.5)*HOP-lead-times[:,None])/SR
    relative = np.where(t<0.,-t/limits[:,0:1],t/limits[:,1:2])
    valid = (relative<1.)&(ids>=0)&(ids<len(center))
    # One boundary per frame, even for adjacent rapid jumps.
    chosen = ids[valid]
    if len(np.unique(chosen))!=len(chosen):
        raise ValueError("Overlapping glide neighborhoods")
    pred = profile(tensor(t),tensor(change),tensor(limits),parameters).cpu().numpy()+left[:,None]
    cross = cubic(np.clip((1.-relative)/.42,0.,1.))*amount
    out = center.copy()
    out[chosen] = center[chosen]+cross[valid]*(pred[valid]-center[chosen])
    return out


def checked(spec,state,meta):
    if (type(spec["amount"]) not in (float,int) or not 0.<spec["amount"]<=1. or
            any(spec[k]!=meta[k] for k in ("data","partition"))):
        raise ValueError("Invalid glide gain or source")
    with torch.random.fork_rng(devices=[]):
        net = Glide(Structure(**spec["structure"]))
    net.load_state_dict(state,strict=True)
    if any(not p.isfinite().all() for p in net.parameters()):
        raise ValueError("Nonfinite glide weights")
    return net.eval().requires_grad_(False)


def selected(folder,amount):
    root = Path(folder)
    report = json.loads((root/"report.json").read_bytes())
    obj = torch.load(root/FILE,map_location="cpu",weights_only=True)
    p = obj["proof"]
    best = min(report["history"],key=lambda r:r["score"])
    if (obj["format"]!=FORMAT or sha256(root/FILE)!=report["sha256"] or
            p["module"]!=sha256(Path(__file__)) or p["code"]!=training.fingerprint("score")
            or p!=report["proof"] or obj["selection"]!=best or report["history"][-1]["step"]!=p["steps"]
            or report["selected"]!=best["step"] or not np.isfinite(best["score"])):
        raise ValueError("Supply a completed validated portamento run")
    return obj["weights"],dict(amount=amount,structure=p["structure"],sha256=report["sha256"],step=best["step"],
                                score=best["score"],data=p["data"],partition=p["partition"])
