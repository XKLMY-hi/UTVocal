"""Optional within-singer register response, independent of hand-drawn F0.

A frozen global profile supplies the default timbre. The additional rows
estimate a change per octave at *written* note numbers. Outside the evidence
range the residual stays at the nearest endpoint. The population response
and observation operator still change normally with the written note.
"""
from dataclasses import dataclass
import json
import math

import numpy as np

from . import acoustics as ja, scaling, tract as tr
from .profile import Profile


FORMAT = "utvocal.joint.register_response.v1"
MAX_OCTAVES = 1.5


@dataclass(frozen=True)
class Response:
    profile: Profile
    bounds: np.ndarray
    slope: np.ndarray

    def __post_init__(self):
        if not isinstance(self.profile,Profile):
            raise ValueError("Expected a static timbre profile")
        b = tr.validate(self.bounds,(tr.K,3)).copy()
        x = tr.validate(self.slope,(tr.K,tr.N)).astype(np.float32)
        if (np.any(b<0) or np.any(b>127) or np.any(np.diff(b,axis=1)<0)
                or abs(x.mean(-1)).max()>1.e-5 or abs(x).max()>8.
                or np.any(x[b[:,0]==b[:,2]]!=0.)):
            raise ValueError("Invalid ordered register bounds or spectral slopes")
        x.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self,"slope",x)
        object.__setattr__(self,"bounds",b)

    def offset(self,notes):
        m = tr.checked(notes)[...,None]
        low,center,high = self.bounds.T
        scale = (np.clip(m,low,high)-center)/12.
        return np.clip(scale,-MAX_OCTAVES,MAX_OCTAVES)[...,None]*self.slope

    def project(self,projection):
        base = projection.bank(self.profile.code)
        change = self.offset(np.arange(128))
        q = np.einsum("tij,tvj->tvi",projection.operator,change).astype(np.float32)
        return ja.Bank(base.vowels+q,base.delta+q,base.global_shape)

    def bank(self,voice):
        if voice.proof.get("field")!=self.profile.field:
            raise ValueError("Wrong frequency field")
        return self.project(voice.prior.projection)

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        doc = dict(format=FORMAT,field=self.profile.field,vowels=tr.VOWELS,coverage=self.profile.coverage,
                   code=self.profile.code.tolist(),bounds=self.bounds.tolist(),slope=self.slope.tolist())
        with path.open("x",encoding="utf8") as f:
            json.dump(doc,f,allow_nan=False)

    @classmethod
    def load(cls,path):
        if path.stat().st_size>131072:
            raise ValueError("Unexpectedly large response profile")
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(doc,dict) or doc.get("format")!=FORMAT or doc.get("vowels")!=tr.VOWELS
                or not isinstance(doc.get("coverage"),list)):
            raise ValueError("Unknown response format")
        code = Profile(doc.get("field"),tuple(doc["coverage"]),np.asarray(doc.get("code")))
        return cls(code,np.asarray(doc.get("bounds")),np.asarray(doc.get("slope")))


def locations(note,index,transfer):
    """Return lower, mean, upper measured MIDI. A single layer has zero slope."""
    out = np.zeros((tr.K,3))
    for i in range(tr.K):
        p = note[index==i]
        if not p.size:
            if not transfer:
                continue
            p = note
        if p.max()-p.min()>=3:
            out[i] = p.min(),p.mean(),p.max()
    return out


def fit(field,profile,note,vowel,measurements,precision,*,transfer=False):
    """Fit a regularized residual. All arguments come from support recordings.

    Use the same prior covariance across frequency and vowel as the base
    estimate. The zero-mean register predictor stops a constant shift from
    trivially masquerading as a within-vowel slope.
    """
    note = tr.checked(note)
    vowel = np.asarray(vowel)
    if (not isinstance(profile,Profile) or not isinstance(field,tr.Field) or note.ndim!=1 or not note.size
            or vowel.shape!=note.shape or vowel.dtype.kind not in "iu" or vowel.min()<0 or vowel.max()>=tr.K
            or tuple(np.bincount(vowel,minlength=tr.K))!=profile.coverage
            or type(transfer)!=bool or not math.isfinite(precision) or precision<.01):
        raise ValueError("Invalid register evidence, coverage or prior")
    y = tr.zero_gain(tr.validate(measurements,(len(note),tr.N)))
    y = y-field.predict(note,vowel,profile.code)
    bounds = locations(note,vowel,transfer)
    live = (bounds[:,0]<bounds[:,2])[vowel]
    position = np.clip((note-bounds[vowel,1])/12.,-MAX_OCTAVES,MAX_OCTAVES)*live
    op = tr.operator(note,harmonic=field.harmonic)*position[:,None,None]
    gram = np.zeros((tr.K,tr.N,tr.N))
    rhs = np.zeros((tr.K,tr.N))
    np.add.at(gram,vowel,op.transpose(0,2,1)@op)
    np.add.at(rhs,vowel,(op.transpose(0,2,1)@y[...,None])[...,0])
    h = (field.precision*precision).reshape(tr.K,tr.N,tr.K,tr.N)
    for j in range(tr.K):
        h[j,:,j,:]+=gram[j]
    slope = tr.zero_gain(np.linalg.solve(h.reshape(tr.N*tr.K,-1),rhs.ravel()).reshape(tr.K,tr.N))
    slope[bounds[:,0]==bounds[:,2]] = 0.
    return Response(profile,bounds,slope)


def calibrate(estimator,refs,digest,precision,*,transfer=False):
    private,selection = estimator.choose(refs,digest)
    return fit(estimator.field,private,*scaling.observations(refs),precision,transfer=transfer),selection
