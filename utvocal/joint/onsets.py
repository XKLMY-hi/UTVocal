"""A private consonant memory for attacks after a rest.

Aggregate isolated CV measurements by exact Japanese initial, without its
waveform, phase, duration, gain, fundamental or latent code. A lack of
evidence leaves the shared model in charge. Never move a score landmark.
"""
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from .. import acoustic as am, analysis_v2 as ac
from ..articulation import INITIALS
from ..dsp import HOP


FORMAT = "utvocal.joint.onsets.v1"
KNOTS = 24
SLOTS = np.linspace(-1.,0.,KNOTS)
CENTER = 48
MIN_FRAMES = 3
MAX_FRAMES = 44
ENV = slice(2,2+len(ac.KNOTS))
BANDS = slice(ENV.stop,ENV.stop+len(ac.EDGES)-1)
FLAT = slice(BANDS.stop,am.OUT)
KINDS = ("level","spectrum","full")


def at(x,position):
    ix = np.clip(position,0,len(x)-1)
    j = ix.astype(int)
    d = (ix-j)[:,None]
    return x[j]*(1-d)+x[np.minimum(j+1,len(x)-1)]*d


def compact(frames,width):
    """Given a center at the vowel preutterance, produce a relative trajectory."""
    x = np.asarray(frames)
    if x.shape!=(CENTER*2,ac.CHANNELS) or not np.isfinite(x).all() or not np.isfinite(width):
        raise ValueError("Expected a centered, finite onset observation")
    if not MIN_FRAMES<=width<=MAX_FRAMES:
        return None
    steady = x[CENTER+4:CENTER+16]
    base = np.median(steady[:,ac.LEVEL])
    if base<np.log(.003)/5 or np.median(steady[:,ac.STRENGTH])<.5:
        return None
    y = am.target(x)
    y[:,0] = np.clip(y[:,0]-base,-1.4,.22)
    # Do not transmit a separate gain through the envelope.
    y[:,ENV] -= y[:,ENV].mean(1,keepdims=True)
    return at(y,CENTER-.5+width*SLOTS).astype(np.float32)


def measure(samples,pre):
    """Use the local 480 ms context. The leading part may be silence."""
    a = np.asarray(samples)
    if (a.ndim!=1 or a.dtype.kind!="f" or not np.isfinite(a).all() or type(pre)!=int):
        raise ValueError("Expected finite mono samples and an integer preutterance")
    if pre<MIN_FRAMES*HOP or pre>MAX_FRAMES*HOP or len(a)-pre<20*HOP:
        return None
    x = np.zeros(CENTER*2*HOP,np.float32)
    start = CENTER*HOP
    before,after = min(start,pre),min(start,len(a)-pre)
    x[start-before:start+after] = a[pre-before:pre+after]
    x *= min(10.,.8/max(.0001,float(abs(x).max())))
    return compact(ac.analyze(x,version=ac.REFINED),pre/HOP)


def valid(x):
    return (x.shape==(KNOTS,am.OUT) and x.dtype.kind=="f" and np.isfinite(x).all()
            and x[:,0].min()>=-1.401 and x[:,0].max()<=.221
            and x[:,1].min()>=0 and x[:,1].max()<=1 and abs(x[:,ENV]).max()<=2.
            and abs(x[:,ENV].mean(1)).max()<1.e-5 and abs(x[:,BANDS]).max()<=4.
            and x[:,FLAT].min()>=0 and x[:,FLAT].max()<=1.001)


@dataclass(frozen=True)
class Row:
    initial: str
    evidence: str
    trajectory: np.ndarray

    def __post_init__(self):
        x = np.asarray(self.trajectory)
        if (not isinstance(self.initial,str) or self.initial not in INITIALS[1:] or
                not isinstance(self.evidence,str) or not self.evidence or
                self.evidence!="".join(v for v in "aiueo" if v in self.evidence) or not valid(x)):
            raise ValueError("Invalid consonant trajectory or coverage")
        y = np.array(x,dtype=np.float32,copy=True)
        y.setflags(write=False)
        object.__setattr__(self,"trajectory",y)


@dataclass(frozen=True)
class Memory:
    rows: tuple

    def __post_init__(self):
        if (not isinstance(self.rows,tuple) or not self.rows or any(not isinstance(r,Row) for r in self.rows)
                or len({r.initial for r in self.rows})!=len(self.rows)):
            raise ValueError("Expected one row per available consonant")

    @classmethod
    def build(cls,entries):
        """One vote per vowel. A recording may never support two labels."""
        grouped,seen = {},set()
        for initial,vowel,source,x in entries:
            if (not isinstance(source,str) or not source or source in seen or initial not in INITIALS[1:]
                    or vowel not in tuple("aiueo") or not valid(np.asarray(x))):
                raise ValueError("Duplicated or invalid consonant support")
            seen.add(source)
            own = grouped.setdefault(initial,{})
            if vowel in own:
                raise ValueError("Use a single layer of a voice")
            own[vowel] = x
        rows = []
        for k in INITIALS[1:]:
            if k in grouped:
                t = grouped[k]
                vowels = "".join(v for v in "aiueo" if v in t)
                data = np.median(np.stack([t[v] for v in vowels]),axis=0)
                data[:,ENV] -= data[:,ENV].mean(1,keepdims=True)
                rows.append(Row(k,vowels,data))
        return cls(tuple(rows))

    def save(self,path:Path):
        data = [dict(initial=r.initial,evidence=r.evidence,trajectory=r.trajectory.tolist()) for r in self.rows]
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf8") as f:
            json.dump(dict(format=FORMAT,analysis=ac.REFINED,rows=data),f,allow_nan=False)

    @classmethod
    def load(cls,path:Path):
        if path.stat().st_size>2_000_000:
            raise ValueError("Oversized consonant profile")
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(doc,dict) or doc.get("format")!=FORMAT or doc.get("analysis")!=ac.REFINED
                or not isinstance(doc.get("rows"),list) or len(doc["rows"])>=len(INITIALS)
                or any(not isinstance(r,dict) for r in doc["rows"])):
            raise ValueError("Unknown consonant profile")
        return cls(tuple(Row(r.get("initial"),r.get("evidence"),np.asarray(r.get("trajectory")))
                         for r in doc["rows"]))

    def apply(self,prediction,amount,kind="full"):
        """Adapt only phrase-initial consonants. Preserve all vowels and F0 edits."""
        if type(amount) not in (int,float) or not 0<=amount<=1 or kind not in KINDS:
            raise ValueError("Choose an onset strength from zero to one and a valid treatment")
        if amount==0:
            return prediction
        rows = {INITIALS.index(r.initial):r for r in self.rows}
        p = prediction.plan
        frames = (np.arange(len(p.on))+.5)*HOP-p.lead
        out = am.target(prediction.controls)
        changed = np.zeros(len(frames),bool)
        for start,end in prediction.spans:
            i = int(np.searchsorted(frames,start))
            if i>=len(frames) or not p.consonant[i] or p.initials[i] not in rows:
                continue
            j = p.index[i]
            center = prediction.nuclei[j]
            width = (center-start)/HOP
            if not MIN_FRAMES<=width<=MAX_FRAMES:
                continue
            steps = np.arange(i,np.searchsorted(frames,center))
            body = np.arange(np.searchsorted(frames,center+4*HOP),
                             np.searchsorted(frames,min(end,center+16*HOP)))
            body = body[(p.index[body]==j) & p.on[body] & ~p.consonant[body]]
            if len(body)<4:
                continue
            if not (p.on[steps] & p.consonant[steps] & (p.index[steps]==j)).all():
                raise ValueError("Inconsistent prediction clock")
            level = np.median(out[body,0])
            if level<np.log(.003)/5:
                continue
            row = rows[p.initials[i]]
            t = (frames[steps]-center)/HOP
            donor = at(row.trajectory,(1+t/width)*(KNOTS-1))
            donor[:,0] += level
            prior = out[steps].copy()
            prior[:,ENV] -= prior[:,ENV].mean(1,keepdims=True)
            if kind=="level":
                donor[:,1:] = prior[:,1:]
            elif kind=="spectrum":
                donor[:,:2] = prior[:,:2]
            # Fade out inside the consonant, before the vowel starts.
            weight = np.clip(-t/3.,0.,1.)
            weight = amount*weight**2*(3.-2*weight)
            out[steps] = prior+(donor-prior)*weight[:,None]
            changed[steps] = True
        if not changed.any():
            return prediction
        result = prediction.controls.copy()
        result[changed] = am.controls(out,p)[changed]
        # The deterministic power flux sees one adjacent frame.
        affected = changed[1:] | changed[:-1]
        result[1:,ac.ONSET][affected] = np.maximum(
            np.diff(result[:,ac.BANDS],axis=0)[affected],0.).mean(-1)
        return replace(prediction,controls=result)
