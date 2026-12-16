"""Inference-only expression laws for the harmonic source-filter model."""
import math

import torch

from ..dsp import FFT,SR
from ..expression import PRESSURE,BREATH,Gesture
from .wave import Generator


def press(h,hz,f0,amount):
    """Redistribute the first two lobes while matching their summed power.

    Use a local approximation of the analysis window around each harmonic.
    A flat region near each peak avoids a different gain as F0 crosses bins.
    """
    order = hz/f0
    first = (1.5-2.*abs(order-1.)).clamp(0.,1.)
    second = (1.5-2.*abs(order-2.)).clamp(0.,1.)
    pair = (first+second).clamp(0.,1.)
    tilt = (2.25*math.log(10.)/20.)*amount*(second-first)
    distance = torch.minimum(abs(hz-f0),abs(hz-2.*f0))*(FFT/SR)
    before = h.square()*torch.exp(-1.35*distance.square())
    after = before*torch.exp(2.*tilt)
    change = ((before.sum(-1,keepdim=True)+1.e-12)/(after.sum(-1,keepdim=True)+1.e-12))
    return h*torch.exp(tilt+.5*pair*change.log())


class ExpressiveGenerator(Generator):
    def gesture(self,h,n,f0,v,fx):
        if not fx.enabled[PRESSURE] and not fx.enabled[BREATH]:
            return super().gesture(h,n,f0,v,fx)
        flags = list(fx.enabled)
        flags[PRESSURE] = flags[BREATH] = False
        # Warp resonances before adjusting H1 and H2. Brightness is
        # unchanged below 2.25 F0 and does not select the contact ratio.
        h,n = super().gesture(h,n,f0,v,Gesture(fx.curves,fx.attack,tuple(flags),fx.offset))
        if fx.enabled[BREATH]:
            # Keep the added turbulence close to vowel resonances. A large
            # blanket boost to diffuse energy can fill the valleys of /i/.
            m = fx.col(BREATH)*v.square()
            band = ((self.hz-250.)/800.).clamp(0,1)*((6800.-self.hz)/1200.).clamp(0,1)
            n = n*torch.exp(.85*m.clamp_max(0.)+.28*m.clamp_min(0.))+.14*m.clamp_min(0.)*h*band
        if fx.enabled[PRESSURE]:
            h = press(h,self.hz,f0,fx.col(PRESSURE))
        return h,n
