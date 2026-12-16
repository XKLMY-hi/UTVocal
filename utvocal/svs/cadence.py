"""Note-local vibrato phase and pre-beat voicing for the score preview."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..dsp import SR,HOP


def sustain(c,output):
    """Grow from the center and resolve the last positive lobe into the release.

    Integrate the predicted rate backwards so an unrelated note inserted at
    the start of the song cannot rotate the subsequent carrier. No observed
    phase, absolute key or singer is used. Keep the note mean fixed.
    """
    if output.shape!=(len(c.base),4) or not np.isfinite(output).all():
        raise ValueError("Expected predicted rate and depth for each score frame")
    result = np.zeros(len(c.index),np.float64)
    bounds = np.searchsorted(c.index,np.arange(len(c.start)+1))
    for i,(a,b) in enumerate(zip(c.start,c.end,strict=True)):
        if b-a<.36*SR:
            continue
        ids = bounds[i]+np.flatnonzero(c.active[bounds[i]:bounds[i+1]])
        if not len(ids):
            continue
        rate = gaussian_filter1d(output[ids,3].astype(float),16.,mode="nearest")
        hz = (rate+5.6).clip(4.15,7.6)
        cycles = np.cumsum(hz)*(HOP/SR)
        carrier = np.cos(2.*np.pi*(cycles-cycles[-1]))
        ramp = np.minimum((c.age[ids]-.09)/.15,c.left[ids]/.09).clip(0.,1.)
        amount = gaussian_filter1d(output[ids,2].astype(float),9.,mode="nearest")
        weight = amount.clip(0.,1.05)*ramp*ramp*(3.-2.*ramp)
        delta = weight*(carrier-weight@carrier/max(1.e-7,weight.sum()))
        result[ids] = 100.*delta/max(1.,abs(delta).max(initial=0.))
    return result


def pickups(curve,items,marks,lead):
    """Voice a pre-beat consonant after silence on its own upcoming pitch.

    Connected notes retain their portamento. This only touches the prediction
    step. The host can still draw a different pitch through the pickup.
    """
    result = np.asarray(curve,np.float32).copy()
    t = (np.arange(len(result))+.5)*HOP-lead
    for j,item in enumerate(items):
        if j and items[j-1].end==item.start:
            continue
        a,b = t.searchsorted([marks[j,0],item.start])
        if b>a and b<len(t) and t[b]<item.end:
            result[a:b] = result[b]
    return result
