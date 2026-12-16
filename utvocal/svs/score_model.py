"""Japanese SVS front end. The editable F0 is never an acoustic-model input.

Use a deterministic conditional center for editing. A small rectified-flow
head can sample departures from it with explicit strength and seed. The
shared context is detached for that auxiliary objective.
"""
import math

import torch
from torch import nn

from .. import acoustic as am, tuning
from ..joint import acoustics as ja, sequence as seq, tract as tr
from .config import ScoreConfig
from .wave import Temporal


def stack(width,depth):
    return nn.Sequential(*(Temporal(width,2*width,(1,2,4,8,16)[i%5],1./math.sqrt(depth))
                           for i in range(depth)),nn.LayerNorm(width))


def head(width,channels):
    layer = nn.Linear(width,channels)
    nn.init.normal_(layer.weight,std=.03/math.sqrt(width))
    nn.init.zeros_(layer.bias)
    return layer


def centered(y):
    shape = y[...,ja.SHAPE]
    return torch.cat((y[...,:2],shape-shape.mean(-1,keepdim=True),y[...,ja.SHAPE.stop:]),-1)


class PitchModel(nn.Module):
    """A relative-interval model. Corrections are in semitones."""
    def __init__(self,width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(tuning.CHANNELS,width),stack(width,5),head(width,1))

    def forward(self,features):
        return self.net(features).squeeze(-1).float()


class ResidualFlow(nn.Module):
    def __init__(self,width,depth):
        super().__init__()
        self.state = nn.Linear(am.OUT,width)
        self.time = nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks = stack(width,depth)
        self.velocity = head(width,am.OUT)

    def forward(self,h,x,t):
        a = t*math.pi
        time = torch.cat((t,a.cos(),a.sin(),(a*2).cos(),(a*2).sin()),-1)
        p = self.state(x)+self.time(time)+h
        return self.velocity(self.blocks(p)).float()

    @torch.no_grad()
    def sample(self,h,seed,steps):
        if type(steps)!=int or not 1<=steps<=16 or type(seed)!=int or not 0<=seed<2**63:
            raise ValueError("Use a fixed integer seed and one to sixteen integration steps")
        rng = torch.Generator(device=h.device).manual_seed(seed)
        x = torch.randn((*h.shape[:2],am.OUT),device=h.device,generator=rng)
        for i in range(steps):
            t = x.new_full((len(x),1,1),i/steps)
            x = x+self(h,x,t)/steps
        return centered(x.clamp(-3.,3.))


class ScoreModel(nn.Module):
    def __init__(self,config=ScoreConfig()):
        super().__init__()
        w = config.width
        self.symbols = nn.Embedding(seq.COUNT,24)
        self.stem = nn.Linear(3*24+seq.FEATURES+3,w)
        self.global_voice = nn.Sequential(nn.Linear(tr.K*tr.N,w,bias=False),nn.Tanh(),
                                          nn.Dropout(.15),nn.Linear(w,w,bias=False))
        self.local_voice = nn.Linear(tr.N,w,bias=False)
        self.blocks = stack(w,config.depth)
        self.center = nn.Sequential(nn.Linear(w,w),nn.SiLU(),head(w,am.OUT))
        self.pitch = PitchModel(config.pitch_width)
        self.flow = ResidualFlow(w,config.flow_depth)

    def forward(self,tokens,features,midi,code,color):
        # Only written register, neighborhood and static voice information.
        p = ((midi.float()-60.)/12.).clamp(-2.,2.)
        note = torch.stack((p,p*p,p.abs()),-1)
        x = self.stem(torch.cat((self.symbols(tokens).flatten(-2),features,note),-1))
        voice = self.global_voice((code.flatten(1)/.14).clamp(-4.,4.))[:,None]
        x = x+voice+self.local_voice((color/.14).clamp(-4.,4.))
        h = self.blocks(x)
        return centered(self.center(h).float()),h

    @torch.inference_mode()
    def predict(self,tokens,features,midi,code,color,*,variation=0.,seed=421,steps=4):
        if not 0.<=variation<=1.:
            raise ValueError("Set an explicit variation amount between zero and one")
        delta,h = self(tokens,features,midi,code,color)
        if variation:
            delta = delta+variation*self.flow.sample(h,seed,steps)
        return delta
