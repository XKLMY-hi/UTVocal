"""Score-only phrase releases. Three editable level and spectral-tilt knots.

All corrections have compact support inside the last vowel of a phrase.
F0, vowel identity, the acoustic clock, aspiration and silence are unchanged.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import acoustic as am,analysis_v2 as ac
from ..dsp import HOP,SR
from ..provenance import sha256
from . import accent,nuance as nu,training


FORMAT = "utvocal.svs.ending.v1"
NAME = "ending.pt"
CONTROL = "ending_db"
INPUTS = 15
LIMIT = 12.
KNOTS = 3
SUPPORT = .230


@dataclass(frozen=True)
class Window:
    index: int
    end: int
    span: float
    features: np.ndarray

    def basis(self,times):
        """C1 interpolation from zero to the three learned endpoint offsets."""
        left = (self.end-np.asarray(times,dtype=float))/self.span
        q = np.clip((1.-left)*KNOTS,0.,KNOTS)
        w = np.maximum(0.,1.-abs(q[...,None]-np.arange(1,KNOTS+1)))
        return ((w*w*(3.-2.*w))*(left>0.)[...,None]).astype(np.float32)


def windows(items,marks):
    starts,ends,on,nuclei,finish,links = am.timeline(items,marks)
    first = np.maximum.accumulate(np.where(np.r_[False,links],0,np.arange(len(items))))
    # A written gap shorter than the next pickup cannot carry a release.
    pauses = np.r_[on[1:]-finish[:-1],SR]
    for i in np.flatnonzero(np.r_[~links,True]):
        note = items[i]
        width = (finish[i]-nuclei[i])/SR
        if note.nucleus not in nu.tr.VOWELS or width<.12 or pauses[i]<.040*SR:
            continue
        j = max(i-1,first[i])
        step = (note.midi-items[j].midi)/6.
        duration = (ends[i]-starts[i])/SR
        phrase = (ends[i]-starts[first[i]])/SR
        x = np.r_[float(j==i),step,abs(step),(note.midi-64.)/12.,
                  np.log(duration/.4),np.log(width/.4),min(width,1.),np.log(phrase/2.),
                  min(pauses[i]/SR,1.),(nuclei[i]-on[i])/(.1*SR),
                  np.eye(nu.tr.K)[nu.tr.VOWELS.index(note.nucleus)]]
        yield Window(int(i),int(finish[i]),min(SUPPORT,.58*width)*SR,x.clip(-2.,2.).astype(np.float32))


@dataclass(frozen=True)
class Structure:
    width: int = 0

    def __post_init__(self):
        if type(self.width)!=int or self.width not in (0,8,16,32,64):
            raise ValueError("Use a fixed shape or a supported contextual model")


class Release(nn.Module):
    def __init__(self,spec):
        super().__init__()
        self.spec = spec
        self.common = nn.Parameter(torch.zeros(1,KNOTS,2))
        if spec.width:
            self.context = nn.Sequential(nn.Linear(INPUTS,spec.width),nn.Tanh(),
                                         nn.Linear(spec.width,KNOTS*2,bias=False))
            nn.init.zeros_(self.context[-1].weight)

    def forward(self,x):
        y = self.common.expand(len(x),-1,-1)
        if self.spec.width:
            y = y+.35*self.context(x).reshape_as(y)
        return LIMIT*y.tanh()


def tilt():
    f = np.asarray(ac.KNOTS,dtype=np.float32)
    slope = ((f-850.)/1750.).clip(0.,1.)
    return np.r_[slope-slope.mean(),np.array([0.,0.,.48,1.,1.,1.],np.float32)]


@torch.inference_mode()
def proposal(net,spec,items,marks):
    rows = list(windows(items,marks))
    result = np.zeros((len(items),KNOTS,2),np.float32)
    if rows:
        x = torch.as_tensor(np.stack([r.features for r in rows]),device=net.common.device)
        predicted = net(x).cpu().numpy()
        result[[r.index for r in rows]] = predicted*np.array([spec["level"],spec["tilt"]])
    return result.tolist()


def changes(items,marks,lead,n,values):
    if not isinstance(values,list):
        raise ValueError("Keep the release control returned by preview")
    y = np.asarray(values)
    if (y.dtype.kind not in "iuf" or y.shape!=(len(items),KNOTS,2) or not np.isfinite(y).all()
            or np.max(abs(y.astype(float)))>LIMIT):
        raise ValueError("Expected three pairs of dB levels and tilts per note in [-12,12]")
    t = (np.arange(n)+.5)*HOP-lead
    out = np.zeros((n,2),np.float32)
    seen = np.zeros(len(items),bool)
    for r in windows(items,marks):
        seen[r.index] = True
        a,b = t.searchsorted((r.end-r.span,r.end))
        out[a:b] = r.basis(t[a:b])@y[r.index]
    if y[~seen].any():
        raise ValueError("Only the last vowel before a pause may carry a release")
    return out


def apply(state,controls,items,marks,lead):
    db = changes(items,marks,lead,len(controls),state.get(CONTROL))
    z = np.empty((len(controls),nu.C),np.float32)
    z[:,0] = db[:,0]
    z[:,1:] = db[:,1:]*tilt()
    return nu.transform(controls,z/nu.tr.DB,1.,"joint")


def context(meta):
    # This predictor corrects a particular musical front end. Waveform steps
    # can be varied independently in the score-only transfer experiment.
    return dict(data=meta["data"],partition=meta["partition"],
                score=meta["selection"]["score"],clock=meta["accent"]["clock"],
                accent=meta["accent"]["selected"],amount=meta["accent"]["amount"],
                syllables=meta.get("syllables"),balance=meta.get("band_balance"),
                cadence=meta.get("cadence"),performance=meta["performance"]["sha256"],
                amounts=meta["performance"]["amounts"])


def checked(spec,state,meta):
    if ("accent" not in meta or "performance" not in meta or context(meta)!=spec["context"]
            or not any(spec[k] for k in ("level","tilt"))
            or any(type(spec[k]) not in (float,int) or not 0.<=spec[k]<=1. for k in ("level","tilt"))):
        raise ValueError("Use a release trained for these score and phrasing models")
    with torch.random.fork_rng(devices=[]):
        net = Release(Structure(**spec["structure"]))
    net.load_state_dict(state,strict=True)
    if not all(torch.isfinite(v).all() for v in net.parameters()):
        raise ValueError("Nonfinite release weight")
    return net.eval().requires_grad_(False)


def selected(folder,level,tilt_amount):
    path = Path(folder)
    report = json.loads((path/"report.json").read_bytes())
    model = torch.load(path/NAME,map_location="cpu",weights_only=True)
    p = model["proof"]
    best = min(report["history"],key=lambda r:r["score"])
    if (report["sha256"]!=sha256(path/NAME) or report["proof"]!=p or model["format"]!=FORMAT
            or p["code"]!=training.fingerprint("wave") or p["module"]!=sha256(Path(__file__))
            or p["transform"]!=sha256(Path(nu.__file__)) or p["accent"]!=sha256(Path(accent.__file__))
            or model["validation"]!=best or report["selected"]!=best["step"]
            or not math.isfinite(best["score"]) or report["history"][-1]["step"]!=p["steps"]):
        raise ValueError("Use a complete, validated phrase release")
    return model["weights"],dict(context=p["context"],structure=p["structure"],level=level,tilt=tilt_amount,
                                 sha256=report["sha256"],step=best["step"],score=best["score"])
