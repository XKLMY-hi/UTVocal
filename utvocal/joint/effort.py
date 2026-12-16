"""Pitch-locked spectral response to a sung change in effort.

The learned table encodes ensemble differences from piano to forte. It has
no singer lookup and reads nominal MIDI only. Keep the existing explicit
level envelope separate. On a neutral score, +/- 1 spans the two endpoints.
"""
from dataclasses import dataclass
import json

import numpy as np

from .. import analysis_v2 as ac
from ..expression import unique_keys
from . import anchor, sequence as seq, tract as tr


FORMAT = "utvocal.joint.effort.v1"
REGISTERS = np.arange(42,85,3)
N = len(ac.KNOTS)
BANDS = 9   # up to 13 kHz, retain the higher residual as recorded
D = N+BANDS
LIMIT_DB = 12.
SHAPE = (len(REGISTERS),tr.K,D)


@dataclass(frozen=True)
class Model:
    table: np.ndarray
    proof: dict

    def __post_init__(self):
        if not isinstance(self.proof,dict):
            raise ValueError("Require a record of the estimator")
        x = np.asarray(self.table,dtype=float)
        if (x.shape!=SHAPE or not np.isfinite(x).all() or np.max(abs(x))*tr.DB>LIMIT_DB+1.e-5
                or np.max(abs(x[...,:N].mean(-1)))>1.e-6):
            raise ValueError("Expected bounded spectral differences with zero envelope gain")
        x = x.copy()
        x.setflags(write=False)
        object.__setattr__(self,"table",x)

    def save(self,path):
        payload = dict(format=FORMAT,registers=REGISTERS.tolist(),vowels=tr.VOWELS,
                       table=self.table.tolist(),proof=self.proof)
        data = json.dumps(payload,allow_nan=False,separators=(",",":"))
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("x",encoding="utf8") as f:
            f.write(data)

    @classmethod
    def load(cls,path):
        if path.stat().st_size>1024**2:
            raise ValueError("Unexpected effort model size")
        doc = json.loads(path.read_text(encoding="utf8"),object_pairs_hook=unique_keys)
        if (not isinstance(doc,dict) or set(doc)!={"format","registers","vowels","table","proof"}
                or doc["format"]!=FORMAT or doc["registers"]!=REGISTERS.tolist()
                or doc["vowels"]!=tr.VOWELS):
            raise ValueError("Incompatible effort model")
        return cls(doc["table"],doc["proof"])

    def at(self,midi,category):
        m,v = np.broadcast_arrays(np.asarray(midi),np.asarray(category))
        if (not np.isfinite(m).all() or not np.issubdtype(v.dtype,np.integer)
                or (m<0).any() or (m>127).any() or (v<0).any() or (v>=tr.K).any()):
            raise ValueError("Use a written MIDI note and a Japanese vowel")
        z = np.clip((m.astype(float)-REGISTERS[0])/3.,0.,len(REGISTERS)-1)
        i = z.astype(int)
        j = np.minimum(i+1,len(REGISTERS)-1)
        return self.table[i,v]+(z-i)[...,None]*(self.table[j,v]-self.table[i,v])

    def change(self,controls,midi,category,amount,*,bands=True):
        """Apply a signed fraction of the full contrast on selected frames."""
        x = np.asarray(controls)
        z = np.broadcast_to(np.asarray(amount,dtype=float),x.shape[:-1])
        if (not x.ndim or x.shape[-1]!=ac.CHANNELS or not np.issubdtype(x.dtype,np.floating)
                or not np.isfinite(x).all() or not np.isfinite(z).all() or (abs(z)>1.).any()):
            raise ValueError("Invalid controls or effort outside [-1,1]")
        w = z*np.clip((x[...,ac.STRENGTH]-.45)/.45,0.,1.)*(x[...,ac.ACTIVE]>.5)
        update = self.at(midi,category)*w[...,None]
        if update.shape!=(*x.shape[:-1],D):
            raise ValueError("Expected one contrast per frame")
        result = x.copy()
        live = w[...,None]!=0
        env = x[...,ac.ENV]
        result[...,ac.ENV] = np.where(live,anchor.bounded(env+update[...,:N]),env)
        if bands:
            # Preserve summed power exactly over the adjusted bands, without
            # raising a low-level residual beyond the band's previous budget.
            s = slice(ac.BANDS.start,ac.BANDS.start+BANDS)
            previous = x[...,s].astype(float)
            raw = previous+update[...,N:]
            scale = (np.logaddexp.reduce(previous*10.,axis=-1,keepdims=True)-
                     np.logaddexp.reduce(raw*10.,axis=-1,keepdims=True))/10.
            result[...,s] = np.where(live,raw+scale,previous)
        return result

    def apply(self,controls,script,effort,*,bands=True):
        if (controls.shape!=(len(script.state),ac.CHANNELS) or not np.isfinite(controls).all()
                or not np.issubdtype(controls.dtype,np.floating)):
            raise ValueError("Expected aligned score and controls")
        curve = np.asarray(effort,dtype=float)
        if curve.shape!=script.state.shape or not np.isfinite(curve).all() or (abs(curve)>1.).any():
            raise ValueError("Expected a bounded effort value on every frame")
        out = controls.copy()
        use = script.vowels & (curve!=0.)
        if use.any():
            z = .5*curve[use]*anchor.coverage(script,.030)[use]
            out[use] = self.change(out[use],script.midi[use],script.state[use]-seq.FIRST,z,bands=bands)
        return out
