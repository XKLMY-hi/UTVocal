"""Evaluate target-pitch smoothing before sampling sparse harmonics."""
import torch

from utvocal.analysis_v2 import ENV
from utvocal.v2 import Carrier, interpolate


class FilteredCarrier(Carrier):
    rule = "point"

    def profile(self,p,hz):
        base = super().profile(p,hz)
        if self.rule=="point":
            return base
        if self.rule not in ("log","power","amplitude","linear_mix"):
            raise ValueError("Unknown sampling rule")
        freq = hz*self.orders
        # When the target partial grid is sparser than typical formant features,
        # integrate around each target before sampling. Use only commanded F0.
        fraction = ((hz-340.)/240).clamp(0,1)
        offset = .33*hz*fraction
        readings = interpolate(p[...,ENV]*5,self.knots,
                               torch.cat([freq-offset,freq+offset],dim=-1))
        a,b = readings.chunk(2,-1)
        log = (a+b+2*base)*.25
        if self.rule=="log":
            return log
        weight = 1. if self.rule=="amplitude" else 2.
        delta = (.25*torch.exp(weight*(a-base))+.5+.25*torch.exp(weight*(b-base))).log()/weight
        if self.rule=="linear_mix":
            return .5*(base+delta+log)
        return base+delta
