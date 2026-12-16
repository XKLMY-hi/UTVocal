"""Recover real vowel movements in the 48 kHz carrier without modifying F0.

Whole-song partitions, separate real controls from the generated residual.
The decoder gets no encoded waveform, recorded phase, or neural targets.
Select the inverse from NIT and PJS validation only, then lock it for testing.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import aligned_cache as cache, joint_panel as jp, short_motion as sm, phrase_audio as pa
from experiments.check_pitch import track
from utvocal import analysis_v2 as ac, code_texture, performance as perf
from utvocal.dsp import HOP,SR
from utvocal.joint import energy, deblur
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


LENGTH = 48
MID = LENGTH//2
BATCH = 16
MODELS = {"base":(0.,4.),"half":(.5,4.),"one":(1.,4.),"double":(2.,4.),
          "wide":(2.,8.),"narrow":(1.,2.)}


@dataclass(frozen=True)
class Clips:
    x: np.ndarray
    windows: tuple
    source: np.ndarray
    midi: np.ndarray
    shapes: np.ndarray
    gallery: np.ndarray

    @property
    def labels(self):
        return np.asarray([w[0] for w in self.windows])


def gather(rows):
    samples,windows,source,midi,truth = [],[],[],[],[]
    for r in rows:
        for v,a,b in jp.windows(r):
            mid = (a+b)//2
            n = mid-MID
            idx = (n+np.arange(LENGTH)).clip(0,len(r.frames)-1)
            w = v,a-n,b-n
            if w[1]<10 or w[2]>LENGTH-10 or not np.array_equal(idx[w[1]:w[2]],np.arange(a,b)):
                raise ValueError("Central target outside crop")
            samples.append(r.frames[idx])
            windows.append(w)
            source.append(r.song)
            value = np.median(r.frames[a:b,ac.PITCH])
            midi.append(69+round(float(value)/100))
            truth.append(r.frames[a:b,ac.ENV].mean(0,dtype=float))
    y = np.array(truth)
    y -= y.mean(1,keepdims=True)
    templates = jp.gallery(source,[v for v,_,_ in windows],midi,y)
    return Clips(np.asarray(samples),tuple(windows),np.asarray(source),np.asarray(midi),y,templates)


def central(audio,clips,pitch):
    """The complete 42.7 ms analyzer and independent 50 ms tracker fit inside each crop."""
    n = len(clips.windows)
    if (audio.shape!=(n,LENGTH*HOP) or pitch.shape!=(n,LENGTH) or not np.isfinite(audio).all()):
        raise ValueError("Mismatched sample and pitch clock")
    starts = np.arange(n)*LENGTH
    windows = [(v,i+a,i+b) for i,(v,a,b) in zip(starts,clips.windows,strict=True)]
    take,local = pa.indices(windows,n*LENGTH)
    values = pa.analyze(audio.reshape(-1),take)
    length = SR//20
    mid = MID*HOP
    center = audio[:,mid-length//2:mid+length//2].reshape(-1)
    f0 = track(center,max_hz=1200.)[::length//(2*HOP)]
    nominal = pitch[:,MID-1:MID+1].mean(1)
    error = abs(1200.*np.log2(f0/440.)-nominal)
    if len(f0)!=n or len(values)!=sum(b-a for _,a,b in windows):
        raise ValueError("Measurement clock drift")
    return values,local,error


def analyze(audio,clips,pitch):
    values,local,error = central(audio,clips,pitch)
    env,valid = jp.diag.features(values,local)
    decision = jp.diag.retrieve(env,valid,clips.gallery)
    measured = jp.diag.retrieve(clips.shapes,np.ones_like(valid),clips.gallery)
    rows = []
    for i,((_,a,b),(_,c,d)) in enumerate(zip(clips.windows,local,strict=True)):
        actual,rendered = clips.x[i,a:b],values[c:d]
        r = sm.measures(rendered,actual)
        raw = sm.shape(actual[:,ac.ENV])
        r.update(goal=sm.mag(sm.delta(raw)),likeness=float(np.mean(abs(sm.shape(rendered[:,ac.ENV])-raw))))
        rows.append(r)
    stats = sm.summarize(rows)
    song = {}
    for name in sorted(set(clips.source)):
        ix = np.flatnonzero(clips.source==name)
        song[str(name)] = sm.summarize([rows[i] for i in ix])["mean"]
    reliable = np.isfinite(error)
    return dict(mean=stats["mean"],n=stats["n"],songs=song,
                labels=jp.diag.compare_labels(clips.labels,measured,decision),
                pitch=dict(total=len(error),measured=int(reliable.sum()),correct=int((error<=50).sum()),
                           octave=int((abs(error-1200.)<=50).sum()),
                           mae=float(error[reliable].mean()) if reliable.any() else None),
                peak=float(np.max(abs(audio))))


def models(a):
    codec = V2Codec(a.checkpoint,a.device)
    energy.configure(codec,"limit")
    return codec,code_texture.load(codec,"flow8",a.code_model),code_texture.Upper.load(codec,a.upper_model)


@torch.inference_mode()
def compare(clips,decoder,trials):
    codec,texture,upper = decoder
    out = defaultdict(list)
    for i in range(0,len(clips.x),BATCH):
        p = torch.as_tensor(clips.x[i:i+BATCH],device=codec.device)
        base = p[...,ac.PITCH:ac.PITCH+1]
        residual = perf.residual(codec,p,texture,seed=421+i)
        for shift in sorted({s for k,s in trials}):
            pitch = base+shift
            spec = upper.apply(codec,p,residual,pitch)
            for key,s in trials:
                if s!=shift:
                    continue
                q = deblur.correct(p,*MODELS[key])
                if not torch.equal(p[...,ac.PITCH:],q[...,ac.PITCH:]):
                    raise ValueError("Pitch or voice status was modified")
                wave = codec.render(spec,q,pitch,None,None,seed=421+i)
                out[key,s].append(wave.cpu().numpy())
    return {key+"/"+str(s):analyze(np.vstack(buffer),clips,clips.x[...,ac.PITCH]+s)
            for (key,s),buffer in out.items()}


def criteria(reports):
    # Keep the three errors in the same unit. The validator gives the two
    # singers equal weight and each song equal weight within singer.
    def loss(r):
        return r["likeness"]+.5*r["vector_error"]+.5*r["step_error"]
    votes = {k:float(np.mean([np.mean([loss(s) for s in group[k+"/0"]["songs"].values()])
                               for group in reports.values()])) for k in MODELS}
    return votes,min(votes,key=votes.get)


def run(a):
    start = time.perf_counter()
    proof = dict(script=sha256(Path(__file__)),device=a.device,
                 code={m.__name__:sha256(Path(m.__file__)) for m in (cache,jp,sm,pa,deblur,energy,perf,ac)},
                 inputs={k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file() and k!="valid"},
                 cache={k:sha256(a.data/k/"index.json") for k in ("nit","pjs")})
    if a.valid:
        before = json.loads(a.valid.read_text(encoding="utf8"))
        if before["split"]!="valid" or proof!=before["proof"]:
            raise ValueError("Use matching validation results and models")
        scores,chosen = criteria(before["reports"])
        if chosen!=before["chosen"] or scores!=before["objective"]:
            raise ValueError("Different validation decision")
        trials = [(k,s) for k in dict.fromkeys(("base",chosen)) for s in (-1200,0,1200)]
    else:
        trials = [(k,0) for k in MODELS]
    decoder = models(a)
    reports = {}
    for name in ("nit","pjs"):
        clips = gather(cache.read(a.data/name,name,a.split))
        print(name,len(clips.x),round(time.perf_counter()-start,1),flush=True)
        reports[name] = compare(clips,decoder,trials)
        print("done",name,round(time.perf_counter()-start,1),flush=True)
    if not a.valid:
        scores,chosen = criteria(reports)
    return dict(proof=proof,reports=reports,chosen=chosen,objective=scores,split=a.split,
                valid=sha256(a.valid) if a.valid else None,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","checkpoint","code-model","upper-model","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--valid",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or a.out.resolve().is_relative_to(a.data.resolve())
            or bool(a.valid)!=(a.split=="test")):
        p.error("Use --valid only and always for testing. Write a new JSON result outside data")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
