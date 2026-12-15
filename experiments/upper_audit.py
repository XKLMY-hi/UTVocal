"""Check high-frequency pitch edits against time-domain phase lags and native reconstruction."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
import torch

from experiments.bandwidth_probe import excerpts
from experiments.melody_leakage import melody, score
from experiments.factorial_pitch import PEAKS,response
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP,SR
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


BANDS = ((300,4500),(5600,6400),(7000,9400),(11000,14700),(16500,19300))
FILTERS = [butter(6,band,btype="bandpass",fs=SR,output="sos") for band in BANDS]


def moving(f0,style):
    # Independent input and desired trajectories. These never come from a model.
    t = np.arange(2*SR)/SR
    source = f0*2**(melody(t,style)/1200.)
    target = 257*2**((108*np.sin(2*np.pi*5.55*t+.8)+155*np.tanh(4*(t-1)))/1200)
    return source,target


def pattern(hz,seed,mix):
    rng = np.random.default_rng(seed)
    phase = hz.cumsum()*(2*np.pi/SR)
    broad,upper = np.zeros_like(hz),np.zeros_like(hz)
    for j in range(1,1+int(20000/hz.min())):
        f = hz*j
        tone = np.sin(phase*j+rng.uniform(0,2*np.pi))/np.sqrt(j)
        if f.min()<6200:
            broad += tone*10**(response(f,PEAKS[seed%len(PEAKS)],-5)/20)*np.clip((6200-f)/500.,0.,1.)
        if f.max()>6600:
            upper += tone*np.clip((f-6600)/500.,0.,1.)*np.clip((20000-f)/550.,0.,1.)
    noise = sosfiltfilt(butter(8,[6600,20000],btype="bandpass",fs=SR,output="sos"),
                         np.random.default_rng(seed+921).normal(size=len(phase)))
    rms = lambda x:x/np.sqrt(np.mean(x*x))
    return (.1*rms(broad)+.007*(np.sqrt(1-mix)*rms(upper)+np.sqrt(mix)*rms(noise))).astype("float32")


def delayed(trajectory):
    # Return the exact time for one earlier cycle, skipping the two edges.
    t = np.arange(len(trajectory))
    current = t[SR//10:-SR//10]
    phase = trajectory.cumsum()/SR
    previous = np.interp(phase[current]-1.,phase,t)
    return current,previous


def time_metrics(signals,src,dst):
    # Evaluate a different statistic from the import-stage magnitude estimator.
    # Upsample the delayed branch before sampling fractional high-band lags.
    values = np.stack(list(signals.values())).astype(float)
    moves = [delayed(t) for t in (src,dst)]
    out = {key:{} for key in signals}
    for (l,_),coeff in zip(BANDS,FILTERS,strict=True):
        band = sosfiltfilt(coeff,values,axis=1)
        fine = resample_poly(band,4,1,axis=1)
        current = band[:,moves[0][0]]
        norm = np.linalg.norm(current,axis=1)
        energy = 20*np.log10((norm+1e-10)/(norm[0]+1e-10))
        scores = []
        for _,previous in moves:
            pos = previous*4
            i = pos.astype(int)
            fraction = pos-i
            other = fine[:,i]*(1-fraction)+fine[:,i+1]*fraction
            corr = (current*other).sum(1)/(norm*np.linalg.norm(other,axis=1)+1e-15)
            scores.append(corr)
        for i,key in enumerate(signals):
            out[key][str(l)] = dict(delta_db=float(energy[i]),src=float(scores[0][i]),dst=float(scores[1][i]))
    return out


@torch.inference_mode()
def dynamic(codec):
    results = []
    for f in (174.,336.):
        for j,style in enumerate(("vibrato","glide","scoops")):
            seed = 817+j
            src,dst = moving(f,style)
            for ratio in (0.,.5,1.):
                x = pattern(src,seed,ratio)
                known = pattern(dst,seed,ratio)
                packet = codec.encode(x)
                p,r,q = codec.prepare(packet)
                idx = np.arange(HOP//2,len(x),HOP)
                target = 1200*np.log2(dst[idx]/440)
                source = 1200*np.log2(src[idx]/440)
                value = torch.tensor(target,device=codec.device,dtype=torch.float32)[None,:,None]
                out = dict(raw=x,ideal=known,plain=codec.model.render(r,p,value,q)[0].cpu().numpy(),
                           moved=codec.render(r,p,value,q,codec.upper(packet))[0].cpu().numpy())
                metrics = time_metrics(out,src,dst)
                pitch = {k:score(x,source,target)["xcorr"] for k,x in out.items() if k!="raw"}
                results.append(dict(f=f,style=style,noise=ratio,bands=metrics,pitch=pitch))
    stats = {}
    for noise in (0.,.5,1.):
        group = [s for s in results if s["noise"]==noise]
        info = {}
        for name in group[0]["pitch"]:
            counts = {q:sum(s["pitch"][name][q] for s in group) for q in ("total","within")}
            groups = {}
            for b in group[0]["bands"][name]:
                rows = [s["bands"][name][b] for s in group]
                groups[b] = {k:float(np.median([r[k] for r in rows])) for k in rows[0]}
            info[name] = dict(**counts,bands=groups)
        stats[str(noise)] = info
        print(noise,[(k,v["within"],np.round(list(v["bands"]["7000"].values()),3)) for k,v in info.items()],flush=True)
    return dict(summary=stats,cases=results)


@torch.inference_mode()
def native(codec,data):
    results = defaultdict(list)
    for row,start,x in excerpts(data,32,validation_only=True):
        if row["split"]!="valid" or row["mode"]!="auto":
            continue
        packet = codec.encode(x)
        p,r,q = codec.prepare(packet)
        target = p[...,ac.PITCH:ac.PITCH+1]
        plain = codec.render(r,p,target,q,None)
        moved = codec.render(r,p,target,q,codec.upper(packet))
        original = torch.tensor(x,device=codec.device)[None]
        spec = codec.model.spectrum(torch.cat([original,plain,moved])).abs()
        def error(v):
            norm = lambda z:torch.linalg.vector_norm(z.flatten(1),dim=1)
            return (norm(v[1:]-v[0])/norm(v[:1]).clamp_min(1e-6)).cpu().numpy()
        a = error(spec)
        b = error(spec[...,ac.LIMITS[6]:ac.LIMITS[8]])
        c = error(spec[...,ac.LIMITS[8]:ac.LIMITS[11]])
        snr = -20*np.log10(np.maximum(1e-12,error(torch.cat([original,plain,moved]))))
        peak = [float(y.abs().max()) for y in (plain,moved)]
        case = dict(start=start,source=row["source_sha256"],family=row["family"])
        for key,val in dict(all_sc=a,presence_sc=b,air_sc=c,snr=snr,peak=peak).items():
            case[key] = [float(z) for z in val]
        results[row["family"].split("/")[0]].append(case)
    summary = {}
    for k,rows in results.items():
        info = {}
        for metric in ("all_sc","presence_sc","air_sc","snr","peak"):
            values = np.array([r[metric] for r in rows])
            info[metric] = dict(median=np.median(values,axis=0).tolist(),lower=int((values[:,1]<values[:,0]).sum()),
                                n=len(rows))
            if metric=="peak":
                info[metric].update(over=(values>1).sum(0).tolist())
        print(k,info,flush=True)
        summary[k] = info
    return dict(summary=summary,cases=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    a = p.parse_args()
    if a.out.exists() or (a.data and a.out.resolve().is_relative_to(a.data.resolve())):
        p.error("Use a fresh report outside the corpus")
    torch.set_num_threads(2)
    codec = V2Codec(a.checkpoint,a.device,retune_upper=True)
    result = dict(checkpoint=codec.checkpoint,device=a.device,torch=str(torch.__version__),numpy=np.__version__,
                  dynamic=dynamic(codec))
    if a.data:
        result.update(corpus=sha256(a.data/"corpus.json"),native=native(codec,a.data))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
