"""Vowel controls in sparse target harmonic grids. No fitted weights or vowel labels."""
import math
import torch

from utvocal.analysis_v2 import ENV
from utvocal.v2 import Carrier,interpolate
from utvocal import high_grid as projection


class SparseCarrier(projection.GridCarrier):
    def profile(self,p,hz):
        if self.rule in ("point","joint","gentle",*projection.RIDGE):
            return super().profile(p,hz)
        initial = Carrier.profile(self,p,hz)
        if self.rule not in ("peak","cap","power","half","full","support","higher","all"):
            raise ValueError("Unrecognized correction rule")
        env = p[...,ENV]*5
        taper = ((hz-410.)/160.).clamp(0,1)
        taper = taper.square()*(3.-2.*taper)
        # Bound loss of the first resonance if it is too low to sample.
        first = initial[...,:1]
        peak = torch.where(self.knots<hz,env,first).amax(-1,keepdim=True)
        db = math.log(10.)/20.
        margin = (peak-first-3*db).clamp(0,9*db)
        if self.rule=="cap":
            margin = margin.clamp_max(6*db)
        if self.rule=="peak":
            margin = (peak-first).clamp(0,9*db)
        if self.rule=="support":
            margin = (peak-first-6*db).clamp(0,12*db)
        new = initial[...,1:]
        if self.rule in ("power","half","full","higher","all"):
            # Four equal-width cells, evaluated halfway inside each cell.
            freq = hz*self.orders[1:]
            logs = interpolate(env,self.knots,torch.cat([freq+i*hz for i in (-.375,-.125,.125,.375)],dim=-1))
            power = torch.stack(logs.chunk(4,dim=-1),dim=-1).mul(2).exp().mean(-1)
            new = torch.lerp(new,power.log()*.5,.5 if self.rule in ("power","half") else 1.)
            if self.rule=="power":
                margin = margin.clamp_max(6*db)
            elif self.rule=="higher":
                margin = torch.zeros_like(margin)
            elif self.rule=="all":
                low = interpolate(env,self.knots,torch.cat([hz*(1+i) for i in (-.375,-.125,.125,.375)],dim=-1))
                margin = .5*(2*low).exp().mean(-1,keepdim=True).log()-first
        target = torch.cat((first+margin,new),dim=-1)
        return torch.lerp(initial,target,taper)
