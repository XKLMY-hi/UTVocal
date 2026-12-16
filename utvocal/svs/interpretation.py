"""Load independently selected musical control weights and combine score predictions."""
from dataclasses import asdict,dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .. import analysis_v2 as ac,tuning
from ..joint import modulation,phrasing
from ..provenance import sha256
from . import cadence,musicianship as mu,training


NAME = "performance.pt"
CADENCES = ("original","pickup","release")


def breath_model(spec):
    return phrasing.Model(spec["mode"],np.asarray(spec["weights"],float),
                          np.asarray(spec["duration"],float),spec["threshold"])


def read_breath(path):
    path = Path(path)
    report = json.loads((path.parent/"report.json").read_bytes())
    model,proof = phrasing.Model.load(path)
    if (report["model"]!=sha256(path) or proof!=report["proof"]
            or proof["code"][phrasing.__name__]!=sha256(Path(phrasing.__file__))):
        raise ValueError("Use a validated breath model and its original report")
    return dict(sha256=report["model"],mode=model.mode,weights=model.weights.tolist(),
                duration=model.duration.tolist(),threshold=model.threshold)


def suggestions(model,items,marks,identifier):
    take = phrasing.mask(items)
    lengths = model.predict(items,marks,flags=take)
    p = model.probability(items)
    return dict(model=identifier,notes=[
        dict(index=i,start=m.start,probability=float(p[i]),enabled=False,
             suggested=bool(lengths[i] and p[i]>=model.threshold),samples=int(lengths[i]))
        for i,m in enumerate(items)])


def dynamics(y,on,db,amount):
    """Replace only a slow voiced trend and preserve consonant attacks and gaps."""
    target = np.asarray(db,dtype=float)
    if (target.shape!=(len(y),) or on.shape!=target.shape or not np.isfinite(target).all()
            or np.max(abs(target),initial=0.)>12.001 or not 0.<=amount<=1.):
        raise ValueError("Expected a bounded score intensity contour")
    original = y[:,ac.LEVEL].astype(float)*mu.DB
    mask = on & (y[:,ac.STRENGTH]>.65) & (original>-45.)
    if not amount or not mask.any():
        return y
    smooth = lambda x:gaussian_filter1d(np.asarray(x,float),10.,mode="constant")
    mass = smooth(mask)
    center = smooth(original*mask)/mass.clip(.05)
    trend = smooth(target*mask)/mass.clip(.05)
    shift = trend-center
    shift -= np.median(shift[mask])
    delta = np.zeros_like(shift)
    edges = np.flatnonzero(np.diff(np.r_[False,on,False]))
    for a,b in edges.reshape(-1,2):
        delta[a:b] = gaussian_filter1d(shift[a:b].clip(-5.,5.)*np.minimum(mass[a:b]*2.,1.),
                                      4.,mode="nearest")
    result = y.copy()
    # acoustic.controls will re-normalize bands to the new level and rebuild onset.
    result[:,ac.LEVEL] += delta*(amount/mu.DB)
    return result


@dataclass(frozen=True)
class Amounts:
    center: float = 1.
    sustain: float = 1.
    dynamics: float = 0.

    def __post_init__(self):
        if any(type(v) not in (float,int) or not 0.<=v<=1. for v in asdict(self).values()):
            raise ValueError("Adjust musical controls between zero and one")


def checked(structure,state):
    with torch.random.fork_rng(devices=[]):
        network = mu.PerformanceModel(mu.Structure(**structure))
    network.load_state_dict(state,strict=True)
    if not all(torch.isfinite(v).all() for v in network.parameters()):
        raise ValueError("Nonfinite expression weights")
    return network.eval().requires_grad_(False)


def selected(folder):
    folder = Path(folder)
    report = json.loads((folder/"report.json").read_bytes())
    path = folder/NAME
    if sha256(path)!=report["sha256"]:
        raise ValueError("Performance weights changed")
    snapshot = torch.load(path,weights_only=True,map_location="cpu")
    proof = snapshot["proof"]
    winner = min(report["history"][1:],key=lambda r:r["score"])
    if (snapshot["format"]!=mu.FORMAT or snapshot["structure"]!=report["structure"]
            or proof!=report["proof"] or proof["module"]!=sha256(Path(mu.__file__))
            or proof["code"]!=training.fingerprint("score") or not math.isfinite(winner["score"])
            or snapshot["step"]!=winner["step"] or report["selected"]!=winner["step"]
            or snapshot["validation"]!=winner or report["history"][-1]["step"]!=proof["options"]["steps"]):
        raise ValueError("Use a complete fit with its best validated performance weights")
    model = checked(report["structure"],snapshot["weights"])
    info = dict(structure=report["structure"],step=winner["step"],score=winner["score"],
                sha256=report["sha256"],data=proof["data"],partition=proof["partition"])
    return model,info


class Interpretation:
    """Predict center and sustain separately. Manual edits replace the full proposal."""
    def __init__(self,performer,tuner,amounts,*,phrasing="original"):
        if phrasing not in CADENCES:
            raise ValueError("Unrecognized note phase")
        self.phrasing = phrasing
        self.performer,self.tuner,self.amounts = performer,tuner,amounts

    def curves(self,units,samples,lead,*,bank_sustain=False):
        c,v = self.performer.plan(units,samples,lead)
        mix = self.amounts.center
        delta = v[:,0].astype(float)*100.
        if mix<1.:
            raw = self.tuner.correction(c.features[:,:tuning.CHANNELS])
            delta = mix*delta+(1.-mix)*raw
        center = tuning.apply_correction(c.base,delta,c.active)
        if self.amounts.sustain:
            movement = cadence.sustain(c,v) if self.phrasing=="release" else mu.sustain(c,v)
            if bank_sustain:
                # The optional bank style acts only on sufficiently long notes.
                # Prevent doubling there while keeping shorter predicted holds.
                movement[(c.end-c.start)[c.index]>=modulation.MIN_LENGTH] = 0.
            delta += self.amounts.sustain*movement
            pitch = tuning.apply_correction(c.base,delta,c.active)
        else:
            pitch = center
        return pitch,center,np.where(c.active,np.clip(v[:,1]*6.,-12.,12.),0.)

    def predict(self,units,samples,lead):
        return self.curves(units,samples,lead)[0]
