"""Test the source and target harmonic grids independently, including the neural high band."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import fft
import torch

from experiments.bandwidth_probe import excerpts
from experiments.factorial_pitch import response, PEAKS
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR, HOP
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


N = 2048
BANDS = ((300,5000),(6600,10000),(10000,16000),(16000,20000))
SHIFTS = (-375.,375.)


def fixture(hz, key, noise_share=0., seconds=.6):
    """A full-band test signal with fixed resonance frequencies, RMS and diffuse proportion."""
    if not 0<=noise_share<=1 or hz < 80:
        raise ValueError("Invalid input fixture")
    n = int(seconds*SR)
    rng = np.random.default_rng(1933+key)
    time = np.arange(n)/SR
    nfft = fft.rfftfreq(n,1./SR)
    noise = fft.rfft(rng.normal(size=n))
    low = np.zeros(n)
    harmonic = np.zeros(n)
    for i in range(1,int(20000/hz)+1):
        f = i*hz
        phase = 2*np.pi*rng.random()
        partial = np.sin(2*np.pi*f*time+phase)
        if f < 5800:
            low += 10**(response(f,PEAKS[key],-6)/20)*partial
        if f >= 6500:
            harmonic += partial/np.sqrt(f)
    band = (nfft>=6500)&(nfft<=20000)
    noise = fft.irfft(noise*band/np.sqrt(np.maximum(nfft,1.)),n=n)

    def normalize(x):
        return x / np.sqrt(np.mean(x*x))

    detail = np.sqrt(1-noise_share)*normalize(harmonic)+np.sqrt(noise_share)*normalize(noise)
    return (.1*normalize(low)+.006*normalize(detail)).astype("float32")


def frames(p):
    # Fixed centers on the input. Exclude onset, activity and edge ambiguities.
    n = (N+HOP-1)//(2*HOP)
    index = np.arange(n,len(p)-n,2)
    support = p[index[:,None]+np.arange(-n,n+1)]
    stable = ((np.min(support[...,ac.STRENGTH],1) >= .9)
              & (np.ptp(support[...,ac.PITCH],axis=1)<40)
              & (np.min(support[...,ac.LEVEL],1)>np.log(.005)/5))
    return index[stable]


def measure(waves, idx, source, target, *, bands=BANDS):
    """Power-weighted cosine of fractional harmonic order (window bias uncorrected).

    A narrow line at an integer multiple contributes near one, a line halfway
    between contributes near minus one. White noise has expectation near zero.
    Compare with matched truth because finite windows reduce the score at low F0.
    """
    if len(idx)==0 or np.any(source<=0) or np.any(target<=0):
        raise ValueError("Expected active, positive frequencies")
    wave = np.stack(list(waves.values())).astype(float)
    times = idx[:,None]*HOP + HOP//2 + np.arange(-N//2,N//2)
    if times.min()<0 or times.max()>=wave.shape[1]:
        raise ValueError("Probe crosses a crop edge")
    win = np.hanning(N)
    power = abs(fft.rfft(wave[:,times]*win, axis=-1))**2
    grid = fft.rfftfreq(N,1/SR)
    ref = power[0].sum()
    out = {k:{} for k in waves}
    for l,r in bands:
        valid = (grid>=l)&(grid<r)
        x = power[...,valid]
        total = x.sum((1,2))
        weight = x/(total[:,None,None]+1e-20)
        scores = [(weight*np.cos(2*np.pi*grid[valid]/f[:,None])).sum((1,2)) for f in (source,target)]
        level = 10*np.log10((total+1e-20)/(ref+1e-20))
        for i,k in enumerate(waves):
            out[k][str(l)] = dict(src=float(scores[0][i]),dst=float(scores[1][i]),db=float(level[i]))
    return out


@torch.inference_mode()
def compare(codec, x, label, *, hz=None, corrected=None):
    packet = codec.encode(x)
    idx = frames(packet.frames)
    if len(idx)<4:
        return dict(**label, retained=len(idx), cases={})
    p,residual,q = codec.prepare(packet)
    model = codec.model
    _,z = codec.tensors(packet)
    muted = codec.residual(p,torch.zeros_like(z))
    if packet.upper_share is not None:
        from utvocal import bandwidth
        share = torch.tensor(packet.upper_share,device=p.device)[None]
        muted = bandwidth.restore(model, muted, p, share)
    predicted = p[...,ac.PITCH:ac.PITCH+1]
    source_hz = 440*np.exp2(packet.frames[idx,ac.PITCH].astype(float)/1200)
    if hz is not None:
        source_hz.fill(hz)
        predicted = torch.full_like(predicted,1200*np.log2(hz/440))
    cases = {}
    for shift in SHIFTS:
        target = predicted+shift
        out = dict(raw=x)
        for key, spec in [("original",residual),("muted",muted)]:
            out[key] = model.render(spec,p,target,q)[0].cpu().numpy()
        if corrected is not None:
            for k,v in corrected(x)(codec, packet, p, residual, target, q).items():
                out[k] = v[0].cpu().numpy()
        ratio = 2**(shift/1200)
        if hz is not None:
            out["truth"] = fixture(hz*ratio,label["key"],label["noise"])
        cases[str(int(shift))] = measure(out,idx,source_hz,source_hz*ratio)
    return dict(**label,retained=len(idx),cases=cases)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    summary = {}
    for group,data in groups.items():
        chosen = [r for r in data if r["cases"]]
        info = dict(total=len(data),count=len(chosen),frames=sum(r["retained"] for r in chosen),bands={})
        for l,_ in BANDS:
            key = str(l)
            if not chosen:
                continue
            reports = [r["cases"] for r in chosen]
            variants = next(iter(reports[0].values()))
            scores = {}
            for k in variants:
                # The two shifts are interventions on one recording, not independent samples.
                def pair_avg(name):
                    return np.array([np.mean([case[k][key][name] for case in record.values()])
                                     for record in reports])
                scores[k] = {name:float(np.median(pair_avg(name))) for name in ("src","dst","db")}
                err = [[abs(case[k][key]["db"]-case["raw"][key]["db"]) for case in rec.values()]
                       for rec in reports]
                scores[k]["energy_mae"] = float(np.median(np.mean(err,axis=1)))
            info["bands"][key] = scores
        summary[group] = info
    return summary


def run(codec, data=None, corrected=None):
    rows = []
    for noise in (0.,.5,1.):
        for key in (0,1,4):
            for hz in (160.,230.,310.,405.):
                label = dict(source=f"analytic_{noise:g}",key=key,f0=hz,noise=noise)
                rows.append(compare(codec,fixture(hz,key,noise),label,hz=hz,corrected=corrected))
    if data:
        for r,start,x in excerpts(data,32,validation_only=True):
            if r["split"]=="valid" and r["family"].startswith("vocalset/"):
                label = dict(source="vocalset",family=r["family"],record=r["source_sha256"],start=start)
                rows.append(compare(codec,x,label,corrected=corrected))
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--correct",action="store_true")
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    args = parser.parse_args()
    if args.out.exists() or (args.data and args.out.resolve().is_relative_to(args.data.resolve())):
        parser.error("Choose a fresh report outside the corpus")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint,args.device)
    method = None
    if args.correct:
        from experiments.upper_pitch import intervention
        method = intervention
    rows = run(codec,args.data,method)
    result = summarize(rows)
    for group,info in result.items():
        print(group,info["count"],"/",info["total"],info["frames"])
        for b,s in info["bands"].items():
            print(b,{k:[round(v[m],3) for m in ("src","dst","db","energy_mae")] for k,v in s.items()})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(checkpoint=codec.checkpoint,device=args.device,torch=str(torch.__version__),
                       numpy=np.__version__,sr=SR,shifts=SHIFTS,bands=BANDS,summary=result,
                       corpus=sha256(args.data/"corpus.json") if args.data else None,cases=rows),
                  f,indent=2,allow_nan=False)
