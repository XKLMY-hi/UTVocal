"""Relative pitch observations from isolated vowels, separate from timbre.

Never use an absolute F0 or a recorded key as an inferred performance style.
Short references can inform the onset only. Estimated modulation is an
optional proposal and its phase is deliberately not copied from a recording.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from .. import analysis_v2 as ac
from ..dsp import HOP, SR


FORMAT = "utvocal.vowel_pitch.v1"
# The search range is a modeling choice, not a physiological cutoff.
RATE_GRID = np.arange(4.25, 7.751, .125)
SUSTAIN = 128
MIN_LENGTH = int(.90*SR)
FIRST = (.025, .075)
SETTLED = (.135, .205)


def basis():
    t = ((np.arange(SUSTAIN)+.5)/SUSTAIN-.5)[:,None]
    z = np.column_stack((np.ones(len(t)),t,t**2))
    projection = np.eye(len(t))-z@np.linalg.pinv(z)
    phase = t*2.*np.pi*RATE_GRID*(SUSTAIN*HOP/SR)
    predictors = np.stack((np.sin(phase),np.cos(phase)),axis=2).transpose(1,0,2)
    design = projection@predictors
    return projection, design, np.linalg.pinv(design), predictors


DETREND, DESIGN, INVERSE, CYCLES = basis()


@dataclass(frozen=True)
class Oscillation:
    rate: float
    depth: float


def measure(cents):
    """Require a repeatable sinusoidal component after removing smooth drift."""
    x = np.asarray(cents,float)
    if x.shape != (SUSTAIN,) or not np.isfinite(x).all():
        raise ValueError("Expected 640 ms of uninterrupted pitch")
    if np.max(abs(np.diff(x))) > 65. or np.ptp(x) > 360.:
        return None
    silence = Oscillation(0.,0.)
    y = DETREND@(x-x.mean())
    if np.std(y) < 5.:
        return silence
    coeff = INVERSE@y
    residual = np.einsum("rij,rj->ri",DESIGN,coeff)-y[None,:]
    loss = np.sum(residual**2,axis=1)
    i = int(loss.argmin())
    depth = float(np.linalg.norm(coeff[i]))
    hz = float(RATE_GRID[i])
    if loss[i] > .4*(y@y) or depth < 10. or hz*SUSTAIN*HOP/SR < 3.:
        return silence
    if depth > 120.:
        return None
    # Reject a single large bend or an onset followed by a flat plateau.
    expected = CYCLES[i]@coeff[i]
    for segment in (slice(None,SUSTAIN//2),slice(SUSTAIN//2,None)):
        a, b = y[segment], expected[segment]
        if a@b <= .30*(b@b) or a@b < .5*np.linalg.norm(a)*np.linalg.norm(b):
            return silence
    return Oscillation(hz,depth)


def relative(t, pitch, valid):
    """Relative attack pitch without reference key, gain, voice name or timing metadata."""
    def median(pair):
        region = (t >= pair[0]) & (t < pair[1])
        chosen = region & valid
        if region.sum() < 4 or chosen.sum() < .6*region.sum():
            return None
        values = pitch[chosen]
        return float(np.median(values)) if np.ptp(values) <= 160. else None
    early, later = median(FIRST), median(SETTLED)
    if early is not None and later is not None and abs(early-later) <= 200.:
        return early-later
    return None


@dataclass(frozen=True)
class Evidence:
    attack: float | None
    motion: Oscillation | None


def extract(frames, start, stop, *, attack=True):
    """Read a known vowel span on the original analysis clock. At most one vote."""
    if (start < 0 or stop <= start or frames.ndim != 2 or frames.shape[1] != ac.CHANNELS
            or stop > (len(frames)+1)*HOP):
        raise ValueError("Invalid source vowel")
    i = max(0, int(np.ceil(start/HOP-.5)))
    j = min(len(frames),int(np.ceil(stop/HOP-.5)))
    p = frames[i:j]
    if not np.isfinite(p).all():
        raise ValueError("Invalid pitch frames")
    t = ((np.arange(i,j)+.5)*HOP-start)/SR
    voiced = (p[:,ac.ACTIVE] > .5) & (p[:,ac.STRENGTH] >= .75) & (p[:,ac.LEVEL] >= np.log(.004)/5)
    cents = p[:,ac.PITCH].astype(float)
    onset = relative(t,cents,voiced) if attack and stop-start >= .24*SR else None
    motion = None
    if stop-start >= MIN_LENGTH:
        # Align at the end, leaving 100 ms before the release.
        end = len(t)-round(.10*SR/HOP)
        begin = end-SUSTAIN
        if begin >= 0 and voiced[begin:end].all():
            motion = measure(cents[begin:end])
    return Evidence(onset,motion)


def finite(x):
    return type(x) in (float,int) and math.isfinite(x)


@dataclass(frozen=True)
class Style:
    attack_count: int
    attack: float
    sustain_count: int
    periodic_count: int
    rate: float
    depth: float

    def __post_init__(self):
        if (any(type(i) is not int or not 0 <= i <= 1000000 for i in
                (self.attack_count,self.sustain_count,self.periodic_count))
                or self.periodic_count > self.sustain_count
                or not all(finite(x) for x in (self.attack,self.rate,self.depth))
                or abs(self.attack)>200. or (self.attack_count < 3 and self.attack != 0.)
                or (self.depth == 0. and self.rate != 0.)
                or self.depth != 0. and (self.periodic_count < 3 or not 4.25 <= self.rate <= 7.75
                                         or not 0. < self.depth <= 80.)):
            raise ValueError("Invalid relative pitch evidence")

    @classmethod
    def from_evidence(cls, records):
        records = list(records)
        onsets = [x.attack for x in records if x.attack is not None]
        held = [x.motion for x in records if x.motion is not None]
        periodic = [x for x in held if x.depth > 0.]
        attack = float(np.median(onsets)) if len(onsets) >= 3 else 0.
        if len(periodic) >= 3 and len(periodic)*2 >= len(held):
            rate = float(np.median([m.rate for m in periodic]))
            depth = min(80.,float(np.median([m.depth for m in periodic]))*len(periodic)/len(held))
        else:
            rate = depth = 0.
        return cls(len(onsets),attack,len(held),len(periodic),rate,depth)

    def save(self, path: Path):
        with path.open("x",encoding="utf8") as f:
            json.dump(dict(format=FORMAT,**asdict(self)), f, allow_nan=False, indent=2)

    @classmethod
    def load(cls,path: Path):
        doc = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(doc,dict) or doc.pop("format",None) != FORMAT or set(doc) != set(cls.__dataclass_fields__):
            raise ValueError("Expected an isolated vowel pitch profile")
        return cls(**doc)

    def apply(self, base, units, lead, *, onset=False, sustain=True):
        """An opt-in proposal on untouched predictions. Never layer over hand edits."""
        x = np.array(base, dtype=np.float64, copy=True)
        if (x.ndim != 1 or not len(x) or not np.isfinite(x).all() or x.min() < -6900 or x.max()>5800
                or lead < 0 or not units or type(onset) is not bool or type(sustain) is not bool):
            raise ValueError("Expected an absolute pitch proposal")
        centers = (np.arange(len(x))+.5)*HOP-lead
        prev = None
        for u in units:
            a,b = u.note.start,u.note.end
            if a < 0 or b <= a or prev is not None and a < prev or b > len(x)*HOP-lead:
                raise ValueError("Invalid note bounds")
            i,j = centers.searchsorted([a,b])
            t = (centers[i:j]-a)/SR
            if (onset and self.attack_count >= 3 and b-a >= .24*SR
                    and (prev is None or a-prev >= .10*SR)):
                current = relative(t,x[i:j],np.ones(len(t),bool))
                if current is not None:
                    weight = self.attack_count/(self.attack_count+5.)
                    delta = np.clip((self.attack-current)*weight,-80.,80.)
                    shape = np.minimum(np.clip(t/.025,0.,1.),np.clip((.135-t)/.060,0.,1.))
                    x[i:j] += delta*(shape*shape*(3.-2.*shape))
            if sustain and self.depth and b-a >= MIN_LENGTH:
                t0 = np.clip((t-.16)/.18,0.,1.)
                t1 = np.clip(((b-a)/SR-t)/.10,0.,1.)
                taper = t0*t1
                y = np.sin(2.*np.pi*self.rate*t)
                y -= (taper@y)/taper.sum()
                x[i:j] += self.depth*y*taper
            prev = b
        return x.clip(-6900.,5800.).astype(np.float32)
