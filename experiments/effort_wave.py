"""Re-synthesize real held piano/forte pairs with and without a shared contrast.

No power or F0 information from the requested performance enters generation.
Each source provides both the baseline and the modified audio. Relative
spectral error, vowel retention, counterpart identity, pitch and power are
reported separately. No examples or measured singer vectors are exported.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import effort_pairs as ep, fit_effort as fit, recover_motion as trial
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.joint import effort as ef
from utvocal.provenance import sha256


BATCH = 16
SEED = 8533
OPTIONS = ("base","shape","both")
SHIFTS = (0,1200)
WINDOW = ep.sd.WINDOW


def checked(path):
    path = path.resolve()
    selection = json.loads((path.parent/"selection.json").read_text(encoding="utf8"))
    model = ef.Model.load(path)
    proof = model.proof
    if (sha256(path)!=selection["sha256"] or proof!=selection["proof"]
            or proof["script"]!=sha256(Path(fit.__file__)) or proof["pairs"]["split"]!="train"
            or set(proof["pairs"]["per_person"])!=ep.sd.allowed("train")
            or proof["choice"]!=min(selection["scores"],key=lambda k:selection["scores"][k]["cost"])
            or any(proof["code"][m.__name__]!=sha256(Path(m.__file__)) for m in (ef,ef.tr,ep,ep.sd))):
        raise ValueError("Require the frozen singer-cross-validated effort model")
    return model


@dataclass(frozen=True)
class Cases:
    rows: tuple
    direction: np.ndarray
    identity: np.ndarray
    note: np.ndarray
    vowel: np.ndarray
    task: np.ndarray
    source: np.ndarray
    other: np.ndarray

    @classmethod
    def from_pairs(cls,rows):
        source = np.array([p.value for r in rows for p in (r.soft,r.loud)])
        def repeat(k):
            return np.repeat([getattr(r,k) for r in rows],2)
        if (not rows or any(r.soft.source==r.loud.source or abs(r.soft.midi-r.loud.midi)>.5 for r in rows)):
            raise ValueError("Expected close-pitch pairs")
        other = source.reshape(len(rows),2,-1)[:,::-1].reshape(source.shape)
        return cls(tuple(rows),np.tile([1,-1],len(rows)),repeat("singer"),repeat("note"),
                   repeat("vowel"),repeat("task"),source,other)


def templates(c):
    """Other exercise only. Every compared singer must have target-style support.

    Vowel queries require all five candidates. Identity uses a separate
    pairwise test against each same-sex rival at the same approximate pitch.
    """
    vowels,people = {},{}
    for i,s in enumerate(c.identity):
        eligible = ((c.task!=c.task[i]) & (c.direction==c.direction[i]) & (abs(c.note-c.note[i])<=3))
        def one(person,v):
            use = eligible & (c.identity==person) & (c.vowel==v)
            if not use.any():
                return None
            w = np.exp(-.5*((c.note[use]-c.note[i])/2.)**2)
            return w@c.other[use,:ef.N]/w.sum()
        cols = [one(s,v) for v in range(ef.tr.K)]
        if all(x is not None for x in cols):
            vowels[i] = np.stack(cols)
        own = cols[c.vowel[i]]
        if own is not None:
            others = [x for name in sorted(set(c.identity))
                      if name!=s and name[0]==s[0] and (x:=one(name,c.vowel[i])) is not None]
            if others:
                people[i] = np.stack([own,*others])
    return vowels,people


def distances(x,usable,c,lookup):
    vowels,people = lookup
    labels = np.full(len(x),np.nan)
    wins = np.full(len(x),np.nan)
    for i,g in vowels.items():
        d = abs(g-x[i]).mean(-1)
        labels[i] = float(usable[i] and d.argmin()==c.vowel[i] and (d==d.min()).sum()==1)
    for i,g in people.items():
        d = abs(g-x[i]).mean(-1)
        wins[i] = float(usable[i])*float(.5+.5*np.sign(d[1:]-d[0]).mean())
    return labels,wins


def observations(wave,pitch):
    local = SimpleNamespace(windows=[(0,WINDOW,2*WINDOW)]*len(wave))
    frames,_,error = trial.central(wave,local,pitch)
    f = frames.reshape(-1,WINDOW,ac.CHANNELS)
    values = np.stack([ep.sd.summary(x) for x in f])
    valid = (f[...,ac.STRENGTH].mean(-1)>=.5) & (f[...,ac.LEVEL].mean(-1)>=np.log(.004)/5.)
    level = f[...,ac.LEVEL].mean(-1)*ef.tr.DB
    return values,valid,error,level


def contrast(model,frames,midi,vowel,direction,arm):
    if arm not in OPTIONS:
        raise ValueError("Unknown spectral intervention")
    if arm=="base":
        return frames
    x = model.change(frames,midi[:,None],vowel[:,None],direction[:,None],bands=arm=="both")
    for k in (ac.LEVEL,ac.STRENGTH,ac.ACTIVE,ac.PITCH,ac.ONSET,ac.FLAT):
        if not np.array_equal(x[...,k],frames[...,k]):
            raise ValueError("Edited a locked control")
    power = lambda q:np.exp(q[...,ac.BANDS].astype(float)*10.).sum(-1)
    if not np.allclose(power(x),power(frames),rtol=3.e-6,atol=1.e-12):
        raise ValueError("Unexpected change to total subband energy")
    return x


@torch.inference_mode()
def render(c,raw,model,decoder,arm,shift):
    codec,texture,upper = decoder
    frames = raw.reshape(-1,3*WINDOW,ac.CHANNELS)
    x = contrast(model,frames,c.note,c.vowel,c.direction,arm)
    pitch = frames[...,ac.PITCH]+shift
    outputs = []
    maximum = 0.
    for i in range(0,len(x),BATCH):
        seed = SEED+i
        p = torch.as_tensor(x[i:i+BATCH],device=codec.device,dtype=torch.float32)
        f = torch.as_tensor(pitch[i:i+BATCH],device=codec.device,dtype=torch.float32)[...,None]
        spec = perf.residual(codec,p,texture,seed)
        spec = upper.apply(codec,p,spec,f)
        wave = codec.render(spec,p,f,None,None,seed).cpu().numpy()
        maximum = max(maximum,float(abs(wave).max()))
        outputs.append(observations(wave,pitch[i:i+BATCH]))
    return tuple(np.concatenate(q) for q in zip(*outputs,strict=True)),maximum


def measures(c,obs,origin,lookup):
    x,usable,f0,level = obs
    initial = origin[0]
    y = c.other
    original = c.source
    n = ef.N
    def error(a,b):
        return abs(a-b).mean(-1)*ef.tr.DB
    def avoid(x):
        return np.maximum(x,1.e-9)
    gap = x[:,:n]-initial[:,:n]
    real = y[:,:n]-original[:,:n]
    alignment = (gap*real).sum(1)/avoid(np.linalg.norm(gap,axis=1)*np.linalg.norm(real,axis=1))
    vowel,person = distances(x[:,:n],usable,c,lookup)
    target = error(x[:,:n],y[:,:n])
    baseline = error(initial[:,:n],y[:,:n])
    return dict(target=target,change=target-baseline,closer=(target<baseline).astype(float),
                band=error(x[:,n:ef.D],y[:,n:ef.D]),alignment=alignment,
                intended=error(real,0.),achieved=error(gap,0.),residual=error(gap,real),
                power=abs(level-origin[3]),pitch=(f0<=50.).astype(float),octave=(abs(f0-1200.)<=50.).astype(float),
                missed=(~np.isfinite(f0)).astype(float),valid=usable.astype(float),vowel=vowel,person=person)


def group(c,data,mask):
    def count(x):
        return int(x[mask & np.isfinite(x)].sum())
    means = {}
    totals = {}
    for k,x in data.items():
        ok = mask & np.isfinite(x)
        votes = [float(np.mean(x[ok & (c.identity==s)])) for s in sorted(set(c.identity[ok]))]
        if votes:
            means[k] = float(np.mean(votes))
        if k in ("vowel","person","pitch","octave","missed","closer","valid"):
            totals[k] = dict(n=int(ok.sum()),value=float(x[ok].sum()) if k=="person" else count(x))
    return dict(n=int(mask.sum()),means=means,counts=totals)


def summarize(c,data):
    select = dict(all=np.ones(len(c.note),bool),louder=c.direction==1,softer=c.direction==-1,
                  **{v:c.vowel==j for j,v in enumerate(ef.tr.VOWELS)},
                  **{s:c.identity==s for s in sorted(set(c.identity))})
    return {key:group(c,data,mask) for key,mask in select.items()}


def choose(reports):
    # Select the output representation only on the original register. Report
    # identity and pitch separately. They must not be traded away silently.
    values = {k:r["all"]["means"]["target"]+fit.BAND_COST*r["all"]["means"]["band"]
              for k,r in reports["0"].items()}
    return dict(costs=values,arm=min(values,key=values.get))


def evaluate(a):
    start = time.perf_counter()
    learner = checked(a.model)
    proof = dict(model=sha256(a.model),device=a.device,seed=SEED,script=sha256(Path(__file__)),
                 decoder={k:sha256(getattr(a,k)) for k in ("checkpoint","code_model","upper_model")},
                 code={m.__name__:sha256(Path(m.__file__)) for m in (fit,ep,ef,trial,perf,ac)})
    selected = None
    if a.valid:
        valid = json.loads(a.valid.read_text(encoding="utf8"))
        if (valid["proof"]!=proof or valid["source"]["split"]!="valid"
                or valid["choice"]!=choose(valid["reports"])):
            raise ValueError("Require a matching, pre-selected validation report")
        selected = valid["choice"]
    rows,info = ep.read(a.measurements,a.data,"test" if a.valid else "valid")
    if any(learner.proof["pairs"][k]!=info[k] for k in ("manifest","analysis")):
        raise ValueError("Different measurement versions")
    c = Cases.from_pairs(rows)
    lookup = templates(c)
    raw = ep.controls(a.measurements,a.data,a.features,rows)
    decoder = trial.models(a)
    reports = {}
    peaks = {}
    print(len(rows),"pairs",len(lookup[0]),len(lookup[1]),"diagnostic windows",flush=True)
    for shift in SHIFTS:
        block = reports[str(shift)] = {}
        for arm in OPTIONS:
            observed,peak = render(c,raw,learner,decoder,arm,shift)
            if arm=="base":
                reference = observed
            result = summarize(c,measures(c,observed,reference,lookup))
            block[arm] = result
            peaks[f"{arm}/{shift}"] = peak
            d = result["all"]
            print(shift,arm,[round(d["means"].get(k,0),4) for k in ("target","band","alignment","person")],
                  d["counts"]["pitch"],d["counts"]["vowel"],round(time.perf_counter()-start,1),flush=True)
    return dict(proof=proof,source=info,reports=reports,peaks=peaks,choice=selected or choose(reports),
                valid=sha256(a.valid) if a.valid else None,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","data","measurements","features","checkpoint","code-model","upper-model","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--valid",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.features,a.data))):
        p.error("Save a fresh JSON outside the corpus")
    torch.set_num_threads(1)
    doc = evaluate(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,allow_nan=False)
