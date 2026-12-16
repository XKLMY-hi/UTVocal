"""Predict relative syllable dynamics independently of the imported singer.

Use written note context and predicted vowel landmarks. A change in timbre
must not change the predicted accent. A separate narrow gain curve keeps the
original consonants, within-vowel spectrum, manual pitch and breath controls.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .. import acoustic as am,analysis_v2 as ac,articulation as art
from ..dsp import HOP,SR
from ..provenance import sha256
from . import storage


FORMAT = "utvocal.svs.accent.v1"
POSITIONS = np.array([.15,.32,.50,.68,.85])
CENTER = 2
DB = 100./np.log(10.)


def clock_id(clock):
    # Stable across BLAS implementations on Windows and Linux.
    return storage.digest([np.rint(x*1.e5).astype(int).tolist()
                           for x in (clock.weights,clock.medians)])


def design(items,marks,*,register=True):
    """One row per written mora. No recording, singer, style, F0 or file key."""
    base = art.design(items)
    start,end,onset,nucleus,finish,joined = am.timeline(items,marks)
    key = np.asarray([m.midi for m in items],float)
    pitch = ((key-np.median(key))/6.).clip(-2.,2.)
    length = (end-start)/SR
    v = np.eye(len(art.NUCLEI))[[art.NUCLEI.index(m.nucleus) for m in items]]
    i = np.arange(len(items))
    first = np.maximum.accumulate(np.where(np.r_[False,joined],0,i))
    last = np.minimum.accumulate(np.where(np.r_[joined,False],len(items)-1,i)[::-1])[::-1]
    offset,remaining = (start-start[first])/SR,(end[last]-end)/SR
    location = (offset+.5*length)/(offset+remaining+length)
    d = np.log(length.clip(.06,2.)/.4)
    if not register:
        base[:,3] = 0.
    absolute = base[:,3].clip(-2.,2.)
    cols = [base,pitch,pitch*pitch,absolute*absolute,d*d,np.minimum(2.,(nucleus-onset)/(.1*SR)),
            np.log(((finish-nucleus)/SR).clip(.03,2.)/.3),location,4.*location*(1.-location),
            v*d[:,None],v*pitch[:,None],v*absolute[:,None],v*absolute[:,None]**2]
    for dist in (offset,remaining):
        edge = (dist==0.)
        cols.extend((edge,edge*d,edge*pitch,v*edge[:,None],np.exp(-dist/.2),np.exp(-dist/.8)))
    for step in (-3,-2,-1,1,2,3):
        j = np.clip(i+step,first,last)
        gap = ((key-key[j])/6.).clip(-2.,2.)
        cols.extend(((i!=j),gap,abs(gap),np.tanh(3.*gap),d[j]))
    return np.column_stack(cols).astype(np.float32)


def windows(items,marks):
    _,_,_,nuclei,finish,_ = am.timeline(items,marks)
    length = finish-nuclei
    times = nuclei[:,None]+length[:,None]*POSITIONS
    radii = np.minimum(.038*SR,.145*length)[:,None]
    return times,radii


def measure(controls,items,marks,lead,*,target=False):
    """Estimate five local mean dB readings. Missing targets retain zero weight."""
    times,width = windows(items,marks)
    x = (np.arange(len(controls))+.5)*HOP-lead
    a,b = np.searchsorted(x,times-width),np.searchsorted(x,times+width)
    level = controls[:,ac.LEVEL].astype(float)*DB
    good = (level>-46.)&(controls[:,ac.STRENGTH]>.70) if target else level>-60.
    n = np.r_[0,np.cumsum(good)]
    total = np.r_[0.,np.cumsum(level*good)]
    live = n[b]-n[a]
    ratio = live/np.maximum(1,b-a)
    y = (total[b]-total[a])/np.maximum(live,1)
    weights = np.where((ratio>=.5)&(live>=2),ratio,0.)
    return y,weights


def relative(level,weights):
    valid = weights[:,CENTER]>0.
    if not valid.any():
        return np.zeros_like(level)
    return (level-np.median(level[valid,CENTER])).clip(-18.,12.)


def apply(controls,items,marks,lead,goal,amount):
    """Preserve relative band powers. Apply only a slow, bounded phrase gain."""
    if (type(amount) not in (float,int) or not 0.<=amount<=1. or
            controls.ndim!=2 or controls.shape[1]!=ac.CHANNELS or
            not np.isfinite(controls).all() or not np.isfinite(goal).all()
            or goal.shape!=(len(items),len(POSITIONS)) or np.max(abs(goal))>30.):
        raise ValueError("Invalid accent target or gain")
    if not amount:
        return controls
    level,w = measure(controls,items,marks,lead)
    if not (w[:,CENTER]>0.).any():
        return controls
    change = (goal-relative(level,w)).clip(-8.,8.)
    # Neighboring anchors help onsets with uncertain timing. Never borrow
    # a level change across a rest or from a missing vowel center.
    shift = (change*.55+change[:,CENTER:CENTER+1]*.45)*w*(w[:,CENTER:CENTER+1]>0)
    times,_ = windows(items,marks)
    _,_,on,_,off,links = am.timeline(items,marks)
    centers = (np.arange(len(controls))+.5)*HOP-lead
    gain = np.zeros(len(controls))
    changes = np.flatnonzero(~links)+1
    for run in np.split(np.arange(len(items)),changes):
        a,b = centers.searchsorted([on[run[0]],off[run[-1]]])
        if b>a:
            y = np.interp(centers[a:b],times[run].ravel(),shift[run].ravel())
            gain[a:b] = gaussian_filter1d(y,3.,mode="nearest")
    out = controls.copy()
    live = (controls[:,ac.LEVEL]*DB>-75.)&(gain!=0.)
    db = controls[live,ac.LEVEL].astype(float)*DB
    delta = np.minimum(gain[live]*amount,np.maximum(-6.-db,0.))/DB
    out[live,ac.LEVEL] += delta
    out[live,ac.BANDS] += delta[:,None]
    out[1:,ac.ONSET] = np.maximum(np.diff(out[:,ac.BANDS],axis=0),0.).mean(-1)
    return out


@dataclass(frozen=True)
class Linear:
    weights: np.ndarray
    register: bool

    def __post_init__(self):
        if (self.weights.shape!=(FEATURES,len(POSITIONS)) or type(self.register)!=bool
                or not np.isfinite(self.weights).all() or np.max(abs(self.weights))>100.):
            raise ValueError("Invalid score accent table")

    def predict(self,items,marks):
        x = design(items,marks,register=self.register)
        y = x@self.weights
        return relative(y,np.ones_like(y))


FEATURES = design((art.Mora(0,SR,60,"","a"),),np.array([[0,0]])).shape[1]


def checked(spec,meta,clock):
    if (spec["format"]!=FORMAT or any(spec[k]!=meta[k] for k in ("data","partition"))
            or spec["clock"]!=clock_id(clock) or type(spec["amount"]) not in (float,int)
            or not 0.<spec["amount"]<=1.):
        raise ValueError("Use accent weights from the matching corpus and timing model")
    return Linear(np.asarray(spec["weights"],np.float32),spec["register"])


def selected(path,amount):
    path = Path(path)
    doc = json.loads(path.read_bytes())
    study = doc["study"]
    if (doc["code"]!=sha256(Path(__file__)) or doc["selected"]=="flat"
            or not all(math.isfinite(v["score"]) for v in study.values())
            or min(study,key=lambda k:study[k]["score"])!=doc["selected"]):
        raise ValueError("Choose a validated accent model fitted to the same features")
    keys = ("format","data","partition","clock","register","weights","selected")
    return dict({k:doc[k] for k in keys},amount=amount,sha256=sha256(path))


def edits(state,n):
    track = state.get("syllable_db")
    if (not isinstance(track,list) or len(track)!=n or
            any(not isinstance(row,list) or len(row)!=len(POSITIONS) or
                any(type(d) not in (int,float) or not -30.<=d<=30. for d in row) for row in track)):
        raise ValueError("Keep five relative levels per syllable in the range -30 to +30 dB")
    return np.asarray(track,float)
