"""Same nominal G4 in neutral, strong and bright Japanese UTAU recordings.

Only the five neutral standalone vowels are seen by the shared-curve arms.
Two further arms use the corresponding layer's five standalone vowels. All
held CV waveforms, including their fundamentals, are for measurement only.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import carrier_split as split, joint_bank as jb
from utvocal import expression, performance as perf, techniques
from utvocal.dsp import SR,HOP
from utvocal.joint import effort_curve, energy
from utvocal.provenance import sha256
from utvocal.singer_prior import SingerPrior


LAYERS = ("_G4","強","明")
SETTINGS = {
    "neutral":{},
    "legacy_gain":{"effort":1.},
    "effort":{"effort":1.},
    "quiet":{"effort":-1.},
    "tension":{"tension":1.},
    "pressure":{"pressure":1.},
    "effort_tension":{"effort":1.,"tension":1.},
    "effort_pressure":{"effort":1.,"pressure":1.},
    "belt":{},
    "strong_ref":{},
    "bright_ref":{},
}


def attributes(y,pitch):
    """RMS, brightness and the first pair of harmonics over the scored 80 ms."""
    n = jb.wave.MARGIN
    x = y[:,n*HOP:2*n*HOP].astype(float)
    length = x.shape[1]
    win = x*np.hanning(length)
    p = abs(np.fft.rfft(win,n=8192))**2
    f = np.fft.rfftfreq(8192,d=1./SR)
    def db(lo,hi):
        return 10*np.log10(np.maximum(1.e-15,p[:,(f>=lo)&(f<hi)].sum(1)))
    # Dechirp at commanded F0 for a signed harmonic balance metric. An
    # independent normalized correlation detector separately measures pitch.
    width = np.arange(length)+.5
    a = (np.arange(n)+.5)*HOP
    hz = np.stack([440.*np.exp2(np.interp(width,a,s)/1200.) for s in pitch[:,n:2*n]])
    angle = np.cumsum(hz,axis=1)*(2*np.pi/SR)
    def amplitude(k):
        return 20*np.log10(np.maximum(1.e-12,abs((win*np.exp(1j*k*angle)).sum(1))))
    return dict(level=10*np.log10(np.maximum(1.e-14,np.mean(x*x,axis=1))),
                brightness=db(2300,5000)-db(120,1200),balance=amplitude(1)-amplitude(2))


def synthesize(voices,models,effort,singer,vowel):
    codec,texture,upper = models
    s = jb.request(67,vowel)
    context = jb.window(s)
    base = voices[LAYERS[0]]
    state = base.preview(s)
    pitch = np.asarray(state["cents_from_A4"])
    result = {}
    for name,z in SETTINGS.items():
        actor = voices[{"strong_ref":"強","bright_ref":"明"}.get(name,LAYERS[0])]
        p = actor.prepare(s,state)
        e = expression.Expression.compile(s,p.plan.lead,z)
        if name!="legacy_gain":
            p = effort.apply(p,s,state,actor.timing,e)
        if p.plan.lead or not np.array_equal(p.plan.pitch,pitch):
            raise ValueError("Curve intervention changed the supplied pitch")
        fx = techniques.Techniques(s,0,{"belt":.5},prior=singer) if name=="belt" else None
        y = perf.synthesize(codec,p,kind=texture,expression=e,techniques=fx,upper=upper)
        if y.shape!=(s.samples,) or not np.isfinite(y).all():
            raise ValueError("Invalid spectrum rendering")
        crops = y.reshape(-1,HOP)[context].reshape(len(context),-1)
        encoded = jb.wave.analyze(crops,pitch[context])
        result[name] = encoded,attributes(crops,pitch[context]),float(np.max(abs(y)))
    return result


def measure(views,layers,vowel):
    neutral = layers[LAYERS[0]]
    base,original,_ = views["neutral"]
    for i,k in enumerate(jb.ROLES):
        source = neutral.targets[k,vowel]
        source_shape = jb.centered(source.envelope)
        shapes = np.stack([jb.centered(layer.targets[k,vowel].envelope) for layer in layers.values()])
        templates = {name:np.stack([jb.centered(layer.targets[k,w].envelope) for w in jb.VOWELS])
                     for name,layer in layers.items()}
        def distance(x):
            return abs(shapes-x).mean(-1)*jb.DB
        start = distance(base[0][i])
        for arm,(out,attrs,peak) in views.items():
            x,on,correct,octave = out
            generation = x[i]
            delta = generation-base[0][i]
            d = distance(generation)
            a = {m:float(values[i]-original[m][i]) for m,values in attrs.items()}
            q = jb.classify(generation,on[i],shapes)
            for t,(key,layer) in enumerate(layers.items()):
                target = layer.targets[k,vowel]
                truth = shapes[t]-source_shape
                match = jb.classify(generation,on[i],templates[key])
                dot = np.dot(truth,delta)/max(1.e-12,np.linalg.norm(truth)*np.linalg.norm(delta))
                yield key,arm,dict(vowel=vowel,db=float(d[t]),delta=float(d[t]-start[t]),
                                   closer=int(d[t]<start[t]),style=int(q==t),
                                   label=int(match==jb.VOWELS.index(vowel)),
                                   pitch=int(round(correct[i]*8)),octave=int(round(octave[i]*8)),
                                   pair_cents=float((target.midi-source.midi)*100),
                                   separation=float(np.mean(abs(truth))*jb.DB),
                                   movement=float(np.mean(abs(delta))*jb.DB),
                                   residual=float(np.mean(abs(delta-truth))*jb.DB),alignment=float(dot),
                                   peak=peak,**a)


def summarize(rows):
    if not rows:
        return {"n":0}
    r = dict(n=len(rows))
    for key in ("style","pitch","octave","closer","label"):
        r[key] = sum(v[key] for v in rows)
    for key in ("db","delta","separation","movement","residual","alignment"):
        r[key] = float(np.mean([v[key] for v in rows]))
    for key in ("pair_cents","level","brightness","balance"):
        r[key] = float(np.median([v[key] for v in rows]))
    r["peak"] = max(v["peak"] for v in rows)
    return r


def run(a):
    start = time.perf_counter()
    voice,estimator,codec,texture,upper = split.prepare(a)
    energy.configure(codec,"limit")
    voice.anchor = "mean75"
    available = jb.collect(a.tyc,a.cv)
    layers = {name:available[name] for name in LAYERS}
    effort = effort_curve.Response.load(a.effort_model)
    singer = SingerPrior.load(a.singer_prior)[0]
    source = []
    voices = {}
    for k,l in layers.items():
        if l.midi!=67:
            raise ValueError("Require matched nominal G4 layers")
        source.extend(r.source for r in (*l.references,*l.targets.values()))
        v = copy(voice)
        prof,_ = estimator.choose(l.references,voice.proof["field"])
        v.bank = prof.bank(v)
        voices[k] = v
    if len(source)!=180 or len(set(source))!=len(source):
        raise ValueError("Repeated waveform or incomplete Japanese layer")
    rows = {k:{arm:[] for arm in SETTINGS} for k in LAYERS}
    for vowel in jb.VOWELS:
        results = synthesize(voices,(codec,texture,upper),effort,singer,vowel)
        for k,arm,row in measure(results,layers,vowel):
            rows[k][arm].append(row)
        print(vowel,round(time.perf_counter()-start,1),flush=True)
    report = {}
    for k,arms in rows.items():
        report[k] = {}
        for arm,values in arms.items():
            if len(values)!=55:
                raise ValueError("Incomplete CV evaluation")
            report[k][arm] = dict(all=summarize(values),
                                 matched=summarize([r for r in values if abs(r["pair_cents"])<=50.]),
                                 **{v:summarize([r for r in values if r["vowel"]==v]) for v in jb.VOWELS})
    files = {k:sha256(p) for k,p in vars(a).items() if isinstance(p,Path) and p.is_file()}
    proof = dict(device=a.device,inputs=files,script=sha256(Path(__file__)),
                 code={m.__name__:sha256(Path(m.__file__)) for m in
                       (effort_curve,effort_curve.effort,jb,jb.wave,split,perf,energy,expression,techniques)})
    return dict(proof=proof,summary=report,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tyc","cv","joint-model","field","tuner","timing","atlas","effort-model","singer-prior",
                "checkpoint","code-model","upper-model","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc,a.cv))):
        p.error("Use a new numeric report outside the voicebanks")
    torch.set_num_threads(1)
    doc = run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False)
