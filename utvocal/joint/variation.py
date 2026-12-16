"""A pitch-independent stochastic prior for within-vowel spectral motion.

Each short-time temporal mode has its own frequency covariance. Independent
draws are overlap-added in the time domain. The score clock, not a recorded
pitch or a singer ID, decides which vowel to use and when it can change.
"""
from dataclasses import dataclass
import json

import numpy as np

from .. import analysis_v2 as ac
from . import anchor, recenter, sequence as seq, tract as tr


FORMAT = "utvocal.joint.variation.v1"
N = 16     # 80 ms
RATES = N-1
MODES = ("trained","white","diagonal","pooled")
ANGLE = np.pi*np.arange(1,N)[:,None]/N
DCT = np.sqrt(2./N)*np.cos(ANGLE*(np.arange(N)+.5))
COS = np.cos(ANGLE*(np.arange(2*N)+.5))/np.sqrt(N)
SIN = np.sin(ANGLE*(np.arange(2*N)+.5))/np.sqrt(N)
TAPER = np.sin(np.pi*(np.arange(2*N)+.5)/(2*N))


def moments(windows):
    """One covariance sample per stable 80 ms, no DC or common intensity."""
    x = np.asarray(windows,dtype=float)
    if (x.ndim!=3 or x.shape[1:]!=(N,tr.N) or not len(x) or not np.isfinite(x).all()):
        raise ValueError("Need finite voiced windows of 16 frames by 32 frequencies")
    values = DCT@tr.zero_gain(x)
    return np.einsum("bri,brj->rij",values,values)/len(x)


def factor(covariance):
    eigen,basis = np.linalg.eigh(covariance)
    if eigen.min() < -1.e-7:
        raise ValueError("Require a positive semidefinite covariance")
    return (basis*np.sqrt(np.maximum(0.,eigen))[...,None,:])@basis.swapaxes(-1,-2)


@dataclass(frozen=True)
class Model:
    roots: np.ndarray
    proof: dict

    def __post_init__(self):
        x = np.asarray(self.roots,dtype=np.float32)
        if (x.shape!=(tr.K,RATES,tr.N,tr.N) or not isinstance(self.proof,dict)
                or not np.isfinite(x).all() or np.max(abs(x))>3. or np.max(abs(x-x.swapaxes(-1,-2)))>1.e-5):
            raise ValueError("Invalid within-vowel motion statistics")
        y = x.copy()
        y.setflags(write=False)
        object.__setattr__(self,"roots",y)

    @classmethod
    def fit(cls,groups,proof,share=.35):
        """Average the second moments per singer and vowel. Shrink toward the pooled estimate."""
        if not groups or not 0.<=share<=1.:
            raise ValueError("Require training data and a valid shrinkage amount")
        data = []
        for singer in sorted(groups):
            group = groups[singer]
            if set(group)!=set(tr.VOWELS):
                raise ValueError("Every singer needs evidence for each vowel")
            data.append(np.stack([moments(group[v]) for v in tr.VOWELS]))
        cov = np.mean(data,axis=0)
        mixed = cov*(1.-share)+share*np.mean(cov,axis=0)
        return cls(factor(mixed),proof)

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            np.savez(f,format=FORMAT,roots=self.roots,vowels=tr.VOWELS,
                     proof=json.dumps(self.proof,sort_keys=True,allow_nan=False))

    @classmethod
    def load(cls,path):
        if path.stat().st_size>1024**2:
            raise ValueError("Unexpected motion profile size")
        with np.load(path,allow_pickle=False) as data:
            if (set(data.files)!={"format","roots","vowels","proof"} or data["format"].item()!=FORMAT
                    or data["vowels"].item()!=tr.VOWELS):
                raise ValueError("Expected a shared vocal motion model")
            return cls(data["roots"],json.loads(data["proof"].item()))

    def baseline(self,method):
        if method not in MODES:
            raise ValueError("Unknown covariance control")
        if method=="trained":
            return self
        cov = self.roots.astype(float)@self.roots.astype(float).swapaxes(-1,-2)
        if method=="pooled":
            return Model(factor(np.broadcast_to(cov.mean(0),cov.shape)),self.proof)
        if method=="white":
            # Same expected centered power, independent in both dimensions.
            total = np.trace(cov,axis1=2,axis2=3).mean(1)
            value = np.sqrt(total/(tr.N-1))[:,None,None,None]
            return Model(np.broadcast_to(value*tr.CENTER,cov.shape),self.proof)
        values = np.sqrt(np.diagonal(cov,axis1=2,axis2=3))
        return Model(values[...,None]*np.eye(tr.N),self.proof)

    def draw(self,index,length,random):
        if not 0<=index<tr.K or length<=0:
            raise ValueError("Expected an active vowel and positive duration")
        count = (length+N-1)//N
        z = random.standard_normal((count+1,RATES,2,tr.N))
        weights = z@self.roots[index]
        wave = COS.T@weights[:,:,0]+SIN.T@weights[:,:,1]
        wave *= TAPER[None,:,None]
        return (wave[:-1,N:]+wave[1:,:N]).reshape(-1,tr.N)[:length]

    def apply(self,controls,script,amount,*,seed=6107):
        """Preserve timing, phoneme boundaries, loudness, band powers, voicing and pitch."""
        if (controls.shape!=(len(script.state),ac.CHANNELS) or not len(controls)
                or not np.issubdtype(controls.dtype,np.floating) or not np.isfinite(controls).all()
                or type(seed)!=int or not 0<=seed<2**63 or type(amount) not in (float,int) or not 0<=amount<=3.):
            raise ValueError("Use aligned controls, a fixed integer seed and strength in 0..3")
        out = controls.copy()
        if not amount:
            return out
        gates = anchor.coverage(script,.030)
        gates *= np.clip((controls[:,ac.STRENGTH]-.72)/.24,0.,1.)*controls[:,ac.ACTIVE]
        edges = recenter.boundaries(script)
        for i,j in zip(edges[:-1],edges[1:],strict=True):
            if j-i<8 or not script.vowels[i]:
                continue
            w = gates[i:j,None]
            if w.sum()<4.:
                continue
            rng = np.random.default_rng([seed,int(i),int(j)])
            x = tr.zero_gain(self.draw(script.state[i]-seq.FIRST,int(j-i),rng))
            x = (x-(w*x).sum(0)/w.sum())*w*amount
            # Bound the largest centered perturbation over a complete vowel
            # instead of clipping frames independently and biasing its mean.
            x *= min(1.,12./max(1.e-8,tr.DB*np.max(abs(x))))
            change = anchor.bounded(controls[i:j,ac.ENV]+x)
            out[i:j,ac.ENV] = np.where(w>0.,change,controls[i:j,ac.ENV])
        return out
