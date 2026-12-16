"""Score-relative five-axis controls for the V2 research renderer.

The trajectories are intentionally explicit. The signal-processing response is
a testable starting point, not a perceptual model of glottal physiology.
"""
from dataclasses import dataclass
import json
import math

import numpy as np
import torch

from . import analysis_v2 as ac
from .dsp import FFT,HOP,SR,expand
from .score import score_key
from .v2 import interpolate,strength


FORMAT = "utvocal.expression.v1"
NAMES = ("tension","effort","pressure","gender","breath")
TENSION,EFFORT,PRESSURE,GENDER,BREATH = range(len(NAMES))


def template(score):
    return dict(format=FORMAT,score_sha256=score_key(score),curves={key:[] for key in NAMES})


def unique_keys(entries):
    result = {}
    for k,v in entries:
        if k in result:
            raise ValueError("Duplicate expression key: "+k)
        result[k] = v
    return result


def number(x,limit=1.):
    if type(x) not in (float,int) or not -limit<=x<=limit or not math.isfinite(x):
        raise ValueError("Expected a finite number in the expression range")
    return float(x)


def frame_grid(score, lead, curves, names, *, minimum=-1.):
    """Sample named score-relative curves and preserve the provided mask."""
    def checked(value):
        x = number(value)
        if x < minimum:
            raise ValueError("Curve outside allowed range")
        return x

    if type(lead) is not int or lead<0 or not isinstance(curves,dict) or set(curves)-set(names):
        raise ValueError("Unknown curve or invalid score lead")
    n = (score.samples+lead+HOP-1)//HOP
    values = np.zeros((n,len(names)),np.float32)
    mask = np.zeros_like(values,dtype=bool)
    t = ((np.arange(n)+.5)*HOP-lead)*1000/SR
    for key,v in curves.items():
        k = names.index(key)
        if type(v) in (float,int):
            values[:,k] = checked(v)
            mask[:,k] = True
            continue
        if not isinstance(v,list) or len(v)==1:
            raise ValueError("Each curve needs a scalar, zero points or at least two points")
        if not v:
            continue
        points = []
        for pair in v:
            if not isinstance(pair,(list,tuple)) or len(pair)!=2:
                raise ValueError("Expected [time_ms, value] pairs")
            ms = number(pair[0],max(lead,score.samples)*1000/SR)
            if (ms < -lead*1000/SR or ms > score.samples*1000/SR
                    or (points and ms<=points[-1][0])):
                raise ValueError("Expression times must increase within the phrase")
            points.append((ms,checked(pair[1])))
        x,y = zip(*points)
        mask[:,k] = (t>=x[0])&(t<=x[-1])
        values[:,k] = np.interp(t,x,y,left=0.,right=0.)
    return values,mask


@dataclass(frozen=True)
class Expression:
    values: np.ndarray
    provided: np.ndarray
    samples: int
    lead: int
    score_sha256: str

    def __post_init__(self):
        frames = (self.samples+HOP-1)//HOP
        if (not 0<=self.lead<self.samples or self.values.shape!=(frames,len(NAMES))
                or self.provided.shape!=self.values.shape or self.provided.dtype!=np.bool_
                or self.values.dtype!=np.float32 or not np.isfinite(self.values).all()
                or np.max(abs(self.values))>1 or self.values[~self.provided].any()):
            raise ValueError("Invalid expression frame grid or absent values")
        self.values.setflags(write=False)
        self.provided.setflags(write=False)

    @classmethod
    def compile(cls,score,lead,curves):
        """Scalars apply to the whole phrase. Point times are ms from score zero."""
        values,mask = frame_grid(score,lead,curves,NAMES)
        return cls(values,mask,score.samples+lead,lead,score_key(score))

    @classmethod
    def load(cls,path,score,lead):
        data = json.loads(path.read_text(encoding="utf-8-sig"),object_pairs_hook=unique_keys)
        if (not isinstance(data,dict) or set(data)!={"format","score_sha256","curves"}
                or data["format"]!=FORMAT or data["score_sha256"]!=score_key(score)):
            raise ValueError("Incompatible expression format or score")
        return cls.compile(score,lead,data["curves"])

    def validate(self,phrase,mode,*,material_effects=False):
        from .score import Score
        score = Score(tuple(u.note for u in phrase.units),phrase.samples-phrase.lead)
        if ((self.samples,self.lead)!=(phrase.samples,phrase.lead) or score_key(score)!=self.score_sha256):
            raise ValueError("Expression timeline no longer matches the score")
        if mode=="material" and not material_effects and np.delete(self.values,EFFORT,axis=1).any():
            raise ValueError("Only effort is enabled for unpitched material without --material-effects")

    def for_unit(self,unit,positions,device):
        """Positions are fractional indices on the global frame-center grid."""
        grid = np.arange(len(self.values))
        levels = np.stack([np.interp(positions,grid,c) for c in self.values.T],axis=1)
        if not levels.any():
            return None
        seconds = ((positions+.5)*HOP-self.lead-unit.note.start)/SR
        # A short lift near the vowel anchor, faster rise on its approach.
        attack = np.exp(-.5*(seconds/np.where(seconds<0,.026,.055))**2)
        return Gesture(torch.as_tensor(levels,dtype=torch.float32,device=device)[None],
                       torch.as_tensor(attack,dtype=torch.float32,device=device)[None,:,None],
                       tuple(bool(c.any()) for c in levels.T),unit.note.start)


class Gesture:
    """Frame-local DSP for a single note. Never edits a cached tensor in place."""
    def __init__(self,curves,attack,enabled,offset):
        self.curves = curves
        self.attack = attack
        self.enabled = enabled
        self.offset = offset

    def col(self,k):
        return self.curves[...,k:k+1]

    def profile(self,carrier,p,hz):
        if not self.enabled[GENDER]:
            return carrier.profile(p,hz)
        # Positive values move spectral resonances upward. Harmonic spacing is fixed.
        stretch = torch.exp2(self.col(GENDER)*(.13))
        if hasattr(carrier, "profile_stretched"):
            return carrier.profile_stretched(p,hz,stretch)
        return interpolate(p[...,ac.ENV]*5,carrier.knots,hz*carrier.orders/stretch)

    def weights(self,w,hz,orders):
        # Preserve the first two harmonics' combined power while changing their
        # ratio. Brightness acts only above that pair. The carrier normalizes
        # total power after both transformations.
        if self.enabled[PRESSURE]:
            pair = w[...,:2]
            db = self.col(PRESSURE)*2.5
            modifier = torch.pow(10.,torch.cat((-db,db),-1)/20.)
            altered = pair*modifier
            ratio = pair.square().sum(-1,keepdim=True)/altered.square().sum(-1,keepdim=True).clamp_min(1e-24)
            w = torch.cat((altered*ratio.sqrt(),w[...,2:]),-1)
        if self.enabled[TENSION]:
            high = ((hz*orders-1300)/2300).clamp(0,1)*(orders>2)
            db = self.col(TENSION)*high*(3.5+2.*self.attack)
            w = w*torch.pow(10.,db/20.)
        return w

    def breath(self,model,spec,p,upper,seed):
        if not self.enabled[BREATH]:
            return spec
        voiced = strength(p).square()
        air = self.col(BREATH)*voiced
        # Negative breath can attenuate existing air, never invent a clean harmonic.
        bins = torch.arange(spec.shape[-1],device=spec.device)*(SR/FFT)
        high = ((bins-6000)/1200).clamp(0,1)
        if upper is not None:
            partial = torch.zeros_like(spec.real)
            partial[...,ac.LIMITS[6]:ac.LIMITS[11]] = upper[...,-5:].index_select(
                -1,model.index[ac.LIMITS[6]:ac.LIMITS[11]]-6)
            high = high*(1-partial)
        keep = torch.pow(10.,air.clamp_max(0)*high*(9./20.))
        # Positive breath follows the actual vowel's resonances at fixed Hz.
        # Noise samples use the phrase note anchor for repeatable local edits.
        rng = torch.Generator(device=p.device).manual_seed((seed+71351+31*self.offset)%2**64)
        white = torch.randn((len(p),p.size(1)*HOP),generator=rng,device=p.device)
        lo,hi = (int(f*FFT/SR) for f in (250,6200))
        freq = bins[lo:hi].view(1,1,-1).expand(len(p),p.size(1),-1)
        stretch = torch.exp2(self.col(GENDER)*.13) if self.enabled[GENDER] else 1.
        shape = torch.exp(5*interpolate(p[...,ac.ENV],model.carrier.knots,freq/stretch))
        shape *= ((freq-250.)/1000).clamp(0,1)*((6200.-freq)/900).clamp(0,1)
        shape = torch.nn.functional.normalize(shape,dim=-1)*math.sqrt(FFT/2.)
        gain = .12*air.clamp_min(0)*torch.exp(5*p[...,ac.LEVEL:ac.LEVEL+1])
        out = spec*keep
        out[...,lo:hi] += model.spectrum(white)[...,lo:hi]*shape*gain
        return out

    def finish(self,audio):
        if not self.enabled[EFFORT] and not self.enabled[TENSION]:
            return audio
        db = (5.+3.*self.attack)*self.col(EFFORT)+1.25*self.attack*self.col(TENSION)
        return audio*torch.pow(10.,expand(db,audio.shape[-1]).squeeze(-1)/20.)
