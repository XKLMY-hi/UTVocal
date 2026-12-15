"""Intervene only in the 5.5-6.5 kHz crossover of the two pitched synthesis paths."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.bandwidth_probe import excerpts
from experiments import high_harmonics as high,upper_audit as audit
from utvocal import analysis_v2 as ac,upper_pitch as upper
from utvocal.dsp import FFT,HOP,SR
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.v2 import interpolate,strength


BAND = slice(ac.LIMITS[5],ac.LIMITS[6])
BANDS = ((300,5000),(5100,5500),(5600,6400),(6600,10000))


def variants(model,x,p,target,amount,seed=421):
    """Use the same energy, diffuse input and edit ramp throughout."""
    base = model.spectrum(x)
    spec = base[...,BAND]
    wanted = torch.exp(10*p[...,ac.BANDS][...,5:6])*(FFT*3/16)
    def power(y):
        return y.abs().square().sum(-1,keepdim=True)
    def normalized(y):
        return y*(wanted/power(y).clamp_min(1e-8)).sqrt()
    edit = ((target-p[...,ac.PITCH:ac.PITCH+1]).abs()/24.).clamp(0.,1.)
    edit = edit.square()*(3-2*edit)
    gate = strength(p)
    lines = upper.harmonic_lines(target,gate,first=5,last=6)
    h = amount.clamp(0.,1.)
    rng = torch.Generator(device=p.device).manual_seed((seed+3281)%2**64)
    noise = torch.randn(x.shape,device=p.device,generator=rng)
    air = normalized(model.spectrum(noise)[...,BAND])
    freq = torch.arange(BAND.start,BAND.stop,device=p.device,dtype=p.dtype)*(SR/FFT)
    profile = interpolate(p[...,ac.ENV]*5,model.carrier.knots,freq.expand_as(spec.real))
    amp = torch.exp(profile-profile.amax(-1,keepdim=True))

    def add_delta(y):
        delta = torch.zeros_like(base)
        delta[...,BAND] = y-spec
        return x+model.synthesize(delta)

    for kind,raw in (("flat",lines),("profile",lines*amp)):
        new,mask = upper.combine(spec,normalized(raw),air,h,edit)
        candidate = add_delta(new)
        actual = power(model.spectrum(candidate)[...,BAND])
        gain = ((wanted+1e-10)/(actual+1e-10)).clamp(.25,16.).sqrt()
        yield kind,add_delta(new*(1+mask*(gain-1)))
        if kind=="flat":
            yield "uncorrected",candidate
            current = power(spec)
            lift = ((wanted+1e-10)/(current+1e-10)).clamp(.25,16.).sqrt()
            yield "energy",add_delta(spec*(1+mask*(lift-1)))


@torch.inference_mode()
def prepare(codec,x):
    packet = codec.encode(x)
    p,r,q = codec.prepare(packet)
    all_bands = codec.upper(packet)
    cross = all_bands[...,:1]
    def evaluate(target):
        ref = codec.render(r,p,target,q,all_bands[...,1:])
        out = dict(base=ref)
        out.update(variants(codec.model,ref,p,target,cross))
        actual = codec.render(r,p,target,q,all_bands)
        if not torch.equal(actual,out["flat"]):
            raise ValueError("Runtime and experiment outputs differ")
        return {k:v.squeeze(0).cpu().numpy() for k,v in out.items()}
    return p,packet.frames,evaluate


def dynamic(codec):
    rows = []
    for f in (174.,336.):
        for j,style in enumerate(("vibrato","glide","scoops")):
            src,dst = audit.moving(f,style)
            for ratio in (0.,.5,1.):
                x = audit.pattern(src,817+j,ratio)
                known = audit.pattern(dst,817+j,ratio)
                p,_,evaluate = prepare(codec,x)
                cents = 1200*np.log2(dst[HOP//2::HOP]/440)
                target = torch.tensor(cents,dtype=p.dtype,device=p.device)[None,:,None]
                out = dict(raw=x,ideal=known,**evaluate(target))
                rows.append(dict(f=f,style=style,noise=ratio,bands=audit.time_metrics(out,src,dst)))
    return rows


def real(codec,data):
    rows = []
    for r,start,x in excerpts(data,32,validation_only=True):
        if r["split"]!="valid" or not r["family"].startswith("vocalset/"):
            continue
        p,grid,evaluate = prepare(codec,x)
        nominal = p[...,ac.PITCH:ac.PITCH+1]
        no_edit = evaluate(nominal)
        if any(not np.array_equal(y,no_edit["base"]) for y in no_edit.values()):
            raise ValueError("Crossover changed the unedited output")
        chosen = high.frames(grid)
        cases = {}
        if len(chosen)>=4:
            hz = 440*np.exp2(grid[chosen,ac.PITCH].astype(float)/1200)
            for shift in high.SHIFTS:
                out = dict(raw=x,**evaluate(nominal+shift))
                cases[str(int(shift))] = high.measure(out,chosen,hz,hz*2**(shift/1200),bands=BANDS)
        rows.append(dict(family=r["family"],record=r["source_sha256"],start=start,
                         retained=len(chosen),cases=cases))
    return rows


def summarize(rows):
    tables = defaultdict(dict)
    for noise in (0.,.5,1.):
        group = [r["bands"] for r in rows if r["noise"]==noise]
        section = tables[str(noise)]
        for band in group[0]["base"]:
            section[band] = {k:{q:float(np.median([r[k][band][q] for r in group])) for q in v[band]}
                             for k,v in group[0].items()}
    return tables


def measured(rows):
    chosen = [r for r in rows if r["cases"]]
    def mean(field,k,b):
        return np.array([np.mean([case[k][b][field] for case in r["cases"].values()]) for r in chosen])
    bands = {}
    for l,_ in BANDS:
        b = str(l)
        table = {}
        for k in next(iter(chosen[0]["cases"].values())):
            deltas = np.array([[case[k][b]["db"]-case["raw"][b]["db"] for case in r["cases"].values()]
                                for r in chosen])
            avg = abs(deltas).mean(1)
            table[k] = dict(src=float(np.median(mean("src",k,b))),dst=float(np.median(mean("dst",k,b))),
                            delta_db=float(np.median(deltas.mean(1))),abs_db=float(np.median(avg)),
                            p90_abs_db=float(np.percentile(avg,90)))
        bands[b] = table
    return dict(retained=len(chosen),total=len(rows),frames=sum(r["retained"] for r in chosen),bands=bands)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists() or (args.data and args.out.resolve().is_relative_to(args.data.resolve())):
        parser.error("Choose a new report outside the corpus")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint,args.device,retune_upper=True)
    rows = dynamic(codec)
    report = dict(checkpoint=codec.checkpoint,torch=str(torch.__version__),device=args.device,
                  script=sha256(Path(__file__)),synthetic=rows,summary=summarize(rows))
    for noise,group in report["summary"].items():
        print(noise,{k:np.round(list(v.values()),3) for k,v in group["5600"].items()},flush=True)
    if args.data:
        cases = real(codec,args.data)
        summary = measured(cases)
        print(summary["bands"]["5600"],flush=True)
        report.update(corpus=sha256(args.data/"corpus.json"),real=cases,validation=summary)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as file:
        json.dump(report,file,indent=2,allow_nan=False)
