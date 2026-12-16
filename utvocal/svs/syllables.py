"""Cross a CV boundary without replacing the preceding or following voice.

Keep the learned attack's relative energy, flatness and voicing. On the
voiced side of the boundary, prefer the resonances predicted for the loaded
bank. An optional articulation clock yields some pre-closure time to the
preceding short vowel. Neither operation uses a performed timing or F0.
"""
from dataclasses import dataclass

import numpy as np

from .. import acoustic as am,analysis_v2 as ac,articulation as art
from ..dsp import SR


MODES = ("standard","color","compact","timing")


def shorten(items,marks):
    """Limit anticipatory consonants only between joined notes; leave nuclei fixed."""
    start,end,onset,nucleus,_,joins = am.timeline(items,marks)
    out = marks.copy()
    for j in np.flatnonzero(joins):
        i = j+1
        if not items[i].initial or items[j].nucleus=="N" or onset[i]>=start[i]:
            continue
        # Keep at least 55% of the learned duration, and at least 25 ms if
        # available. Limit shortening to 35 ms even for extreme tempos.
        width = nucleus[i]-onset[i]
        minimum = min(width,max(round(.025*SR),round(.55*width)))
        target = start[i]-round(.30*(end[j]-start[j]))
        limit = min(start[i],nucleus[i]-minimum,onset[i]+round(.035*SR))
        out[i,0] = max(onset[i],min(target,limit))
    am.timeline(items,out)
    return out


@dataclass(frozen=True)
class Clock(art.Timing):
    def predict(self,items):
        return shorten(items,super().predict(items))


def color(base,changed,seq):
    """Return the sustained color to voiced vowel frames, preserving attack level."""
    if changed is base:
        return base
    ids = seq.vowels & (changed[:,ac.STRENGTH]>.25) & (base[:,ac.STRENGTH]>.25)
    ids &= np.any(changed[:,ac.ENV]!=base[:,ac.ENV],axis=1)
    if not ids.any():
        return changed
    q = np.minimum(changed[ids,ac.STRENGTH],base[ids,ac.STRENGTH])
    w = np.clip((q-.25)/.60,0.,1.)[:,None]
    w = w*w*(3.-2.*w)
    out = changed.copy()
    x = changed[ids,ac.ENV]*(1.-w)+base[ids,ac.ENV]*w
    out[ids,ac.ENV] = x-x.max(1,keepdims=True)
    bands = (changed[ids,ac.BANDS]-changed[ids,:1])*(1.-w)+(base[ids,ac.BANDS]-base[ids,:1])*w
    out[ids,ac.BANDS] = bands-np.log(np.exp(bands*10.).sum(1,keepdims=True))/10.+out[ids,:1]
    out[1:,ac.ONSET] = np.maximum(np.diff(out[:,ac.BANDS],axis=0),0.).mean(-1)
    return out
