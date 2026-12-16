"""Bounded temporal inverse for a held, strongly periodic acoustic envelope.

The analysis Hann window and the decoder's linear interpolation smooth
amplitude motion. A finite first-order inverse can compensate part of that
loss before periodic excitation. No recorded or requested F0 enters the filter.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F

from .. import analysis_v2 as ac
from ..dsp import HOP


def kernel():
    # Integrate each 5 ms triangular interpolation basis under the analysis
    # window. A half-sample origin error is negligible but avoid it anyway.
    time = (np.arange(ac.WINDOW)-ac.WINDOW//2+.5)/HOP
    n = math.ceil(ac.WINDOW/(2*HOP))
    w = np.sin(np.pi*(np.arange(ac.WINDOW)+.5)/ac.WINDOW)**2
    x = (np.maximum(0.,1.-abs(np.arange(-n,n+1)[:,None]-time))@w)/w.sum()
    return .5*(x+x[::-1])


KERNEL = kernel()
RADIUS = len(KERNEL)//2
DB = 100./math.log(10.)


def correct(p,amount=1.,limit_db=4.):
    if (p.ndim!=3 or p.shape[-1]!=ac.CHANNELS or not p.shape[1] or not p.is_floating_point()
            or type(amount) not in (float,int) or not 0<=amount<=4.
            or type(limit_db) not in (float,int) or not 0<limit_db<=8.):
        raise ValueError("Invalid voiced control sequence, gain or bound")
    if not amount:
        return p
    strength = p[...,ac.STRENGTH]*p[...,ac.ACTIVE]
    minimum = -F.max_pool1d(-strength[:,None],len(KERNEL),1,RADIUS)
    gate = ((minimum.transpose(1,2)-.80)/.18).clamp(0.,1.)
    env = p[...,ac.ENV]
    x = env-env.mean(-1,keepdim=True)
    cols = x.transpose(1,2).reshape(-1,1,x.shape[1])
    weights = torch.as_tensor(KERNEL,device=p.device,dtype=p.dtype)[None,None]
    mean = F.conv1d(F.pad(cols,(RADIUS,RADIUS),mode="replicate"),weights)
    trend = mean.reshape(len(p),x.shape[-1],x.shape[1]).transpose(1,2)
    shift = (x-trend)*amount
    cap = limit_db/DB
    # The pairwise range bound also applies after renormalization to peak zero.
    spread = shift.amax(-1,keepdim=True)-shift.amin(-1,keepdim=True)
    proposed = env+shift*(cap/spread.clamp_min(cap))*gate
    projected = (proposed-proposed.amax(-1,keepdim=True)).clamp_min(-ac.LOG_SPAN/5)
    q = p.clone()
    q[...,ac.ENV] = torch.where(gate>0.,projected,env)
    return q
