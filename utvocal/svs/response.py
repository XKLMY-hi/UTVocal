"""Shape the time scales and vibrato response of an existing modulation flow.

The calibrated filters act on the latent change only. They cannot create a
new pitch contour, hold a sound across a rest or change a stored bank code.
At deployment their only inputs are the static event color, preview driver
and generated motion. No waveform analysis is performed at inference.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..provenance import sha256
from . import nuance as nu,training


NAME = "response.pt"
FORMAT = "utvocal.svs.response.v1"
CHANNELS = 13


@dataclass(frozen=True)
class Structure:
    conditional: bool = False
    phase: bool = True

    def __post_init__(self):
        if type(self.conditional)!=bool or type(self.phase)!=bool:
            raise ValueError("Use boolean response options")


def filters():
    x = torch.arange(-nu.PAD,nu.PAD+1,dtype=torch.float32)
    h = torch.stack([torch.exp(-.5*(x/scale)**2) for scale in (2.25,6.)])
    return (h/h.sum(-1,keepdim=True))[:,None]


def tilt():
    freqs = torch.as_tensor(nu.ac.KNOTS,dtype=torch.float32)
    env = ((freqs-900.)/2000.).clamp(0.,1.)
    band = torch.tensor([0.,.08,.52,1.,1.,1.])
    return torch.cat((torch.zeros(1),env-env.mean(),band-band.mean()))


class Response(nn.Module):
    def __init__(self,structure):
        super().__init__()
        self.structure = structure
        self.shared = nn.Parameter(torch.zeros(CHANNELS))
        if structure.conditional:
            self.context = nn.Sequential(nn.Linear(nu.COLOR,32),nn.Tanh(),nn.Linear(32,CHANNELS))
            nn.init.zeros_(self.context[-1].weight)
            nn.init.zeros_(self.context[-1].bias)
        self.register_buffer("kernel",filters(),persistent=False)
        self.register_buffer("slope",tilt(),persistent=False)
        self.register_buffer("energy",F.one_hot(torch.tensor(0),nu.C).float(),persistent=False)
        self.register_buffer("groups",torch.tensor([0]+[1]*nu.N+[2]*6),persistent=False)

    def parameters_for(self,color):
        q = self.shared[None,None]
        if self.structure.conditional:
            q = q+.5*self.context(color)
        return q

    def forward(self,sample,guide,color):
        n,t,c = sample.shape
        if c!=nu.C or guide.shape!=(n,t) or color.shape not in ((n,1,nu.COLOR),(n,t,nu.COLOR)):
            raise ValueError("Expected normalized modulation, a matching driver and a static voice color")
        raw = self.parameters_for(color)
        # Three gains per family, shared across all frequencies in that family.
        gain = torch.exp(math.log(2.5)*raw[...,:9].tanh())
        short,medium,long = (g.index_select(-1,self.groups) for g in gain.chunk(3,-1))
        x = sample.transpose(1,2).reshape(n*c,1,t)
        smooth = F.conv1d(x,self.kernel,padding=nu.PAD).reshape(n,c,2,t)
        fast,slow = smooth.permute(2,0,3,1).unbind(0)
        result = short*sample+(medium-short)*fast+(long-medium)*slow
        if self.structure.phase:
            # A bounded in-phase and quadrature component for effort and tilt.
            phase = torch.stack((guide,F.pad((guide[:,2:]-guide[:,:-2])*2.5,(1,1))),-1).clamp(-2.,2.)
            level,bright = raw[...,9:].tanh().chunk(2,-1)
            result = result+(level*phase).sum(-1,keepdim=True)*self.energy
            result = result+(bright*phase).sum(-1,keepdim=True)*self.slope
        return result.clamp(-4.,4.)


class Calibrated(nn.Module):
    def __init__(self,motion,correction):
        super().__init__()
        self.motion = motion
        self.correction = correction

    def sample(self,color,guide,generator,steps):
        return self.correction(self.motion.sample(color,guide,generator,steps),guide,color)


def checked(spec,state,meta):
    opts = meta.get("nuance",{})
    if (opts.get("sha256")!=spec["flow"] or opts.get("gain")!="joint" or
            opts.get("steps")!=spec["solver"] or opts.get("amount")!=1. or
            meta.get("band_balance","none")!=spec["balance"] or
            any(spec[k]!=meta[k] for k in ("data","partition"))):
        raise ValueError("Calibrate for these flow weights, solver, gain and training data")
    with torch.random.fork_rng(devices=[]):
        model = Response(Structure(**spec["structure"]))
    model.load_state_dict(state,strict=True)
    if any(not torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("Nonfinite modulation response")
    return model.eval().requires_grad_(False)


def selected(folder):
    root = Path(folder)
    doc = json.loads((root/"report.json").read_bytes())
    obj = torch.load(root/NAME,weights_only=True,map_location="cpu")
    p = obj["proof"]
    best = min(doc["history"],key=lambda r:r["score"])
    if (sha256(root/NAME)!=doc["sha256"] or doc["proof"]!=p or obj["format"]!=FORMAT or
            p["code"]!=training.fingerprint("wave") or p["module"]!=sha256(Path(__file__)) or
            p["generator"]!=sha256(Path(nu.__file__)) or doc["selected"]!=best["step"]
            or not math.isfinite(best["score"]) or obj["validation"]!=best or
            doc["history"][-1]["step"]!=p["steps"]):
        raise ValueError("Require a complete, validated time response")
    fields = ("flow","solver","balance","structure","data","partition","wave","objective")
    return obj["weights"],dict({k:p[k] for k in fields},sha256=doc["sha256"],step=best["step"],score=best["score"])
