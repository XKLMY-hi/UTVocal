"""Local-only dynamics of autonomous performances, measured on the actual PCM.

Real and generated vowel interiors must overlap. The scoring mask depends on
the score clock and stable real voicing, never the synthesized signal. Include
dropouts. Average each measure by nucleus, then by singer, not by frame.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from experiments import svs_score_audio as bench,svs_song_vowels as vowels,vocal_phrases as phrases
from utvocal import acoustic as am,analysis_v2 as ac,score_commands
from utvocal.dsp import HOP,SR
from utvocal.joint import tract as tr
from utvocal.provenance import sha256
from utvocal.svs import artifact,runtime


LAGS = (1,2,4,8,16,32)
MIN = 16
EDGE = 8


def intervals(row,items,marks,n):
    """One contiguous common core per actual vowel with a matching written vowel."""
    _,_,_,nuclei,finish,_ = am.timeline(items,marks)
    centers = (np.arange(min(n,len(row.frames)))+.5)*HOP
    candidates = []
    for i,m in enumerate(items):
        if m.nucleus not in tr.VOWELS:
            continue
        for j,p in enumerate(row.phones):
            if p.symbol!=m.nucleus or p.stop<=nuclei[i] or p.start>=finish[i]:
                continue
            a,b = centers.searchsorted([max(p.start,nuclei[i]),min(p.stop,finish[i])])
            a,b = a+EDGE,b-EDGE
            if b-a<MIN:
                continue
            segment = row.frames[a:b]
            good = (segment[:,ac.STRENGTH]>=.75)&(segment[:,ac.LEVEL]>np.log(.006)/5.)
            edges = np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2)
            if len(edges):
                u,v = max(edges,key=lambda pair:pair[1]-pair[0])
                if v-u>=MIN:
                    candidates.append((int(u-v),i,j,int(a+u),int(a+v)))
    taken,used = set(),set()
    for length,i,j,a,b in sorted(candidates):
        if i in taken or j in used:
            continue
        taken.add(i)
        used.add(j)
        yield i,a,b


def features(x):
    shape = tr.zero_gain(x[:,ac.ENV])*tr.DB
    level = x[:,ac.LEVEL]*tr.DB
    high = np.logaddexp.reduce(x[:,ac.BANDS][:,3:6]*10.,axis=1)
    low = np.logaddexp.reduce(x[:,ac.BANDS][:,:2]*10.,axis=1)
    return dict(env=shape,level=level,brightness=(high-low)*tr.DB/10.)


def changes(x,regions):
    g = features(x)
    out = defaultdict(list)
    for i,a,b in regions:
        v = (x[a:b,ac.ACTIVE]>0.)&(x[a:b,ac.LEVEL]>np.log(.006)/5.)
        out["coverage"].append(float(v.mean()))
        for key,y in g.items():
            p = y[a:b]
            for lag in LAGS:
                if len(p)-lag<8:
                    continue
                out[key+str(lag*5)].append(float(np.mean(abs(p[lag:]-p[:-lag]))))
            if len(p)>=80:
                # Separate deliberate 3-9 Hz modulation from very rapid fluctuations.
                slow = gaussian_filter1d(p,10.,axis=0,mode="nearest")
                fast = gaussian_filter1d(p,3.,axis=0,mode="nearest")
                out[key+"_fast"].append(float(np.sqrt(np.mean((p-fast)**2))))
                out[key+"_pulse"].append(float(np.sqrt(np.mean((fast-slow)**2))))
        if len(v)>=80:
            def band(u):
                return (gaussian_filter1d(u,3.,mode="nearest")-gaussian_filter1d(u,10.,mode="nearest"))[6:-6]
            f0 = band(x[a:b,ac.PITCH])
            amp = band(g["level"][a:b])
            # Exclude zero denominators by scoring the absence of modulation as zero.
            denom = max(1.e-6,float(np.linalg.norm(f0)*np.linalg.norm(amp)))
            out["pitch_am"].append(float(f0@amp)/denom if v.all() else 0.)
            out["complete"].append(float(v.all()))
    return out


def compare(measures):
    real = measures["human"]
    result = {}
    for mode,signal in measures.items():
        if set(signal)!=set(real):
            raise ValueError("Observation groups differ")
        stats = {}
        for k,target in real.items():
            x,y = np.asarray(signal[k]),np.asarray(target)
            if not len(y) or x.shape!=y.shape or not np.isfinite(x).all():
                raise ValueError("Incomplete or nonfinite dynamics")
            stats[k] = dict(n=len(y),real=float(y.mean()),sung=float(x.mean()),median=float(np.median(x)),
                            p90=float(np.quantile(x,.9)),mae=float(np.mean(abs(x-y))),
                            distribution=float(np.mean(abs(np.sort(x)-np.sort(y)))))
        result[mode] = stats
    return result


def reduce(rows):
    modes = list(rows[0])
    if any(set(r)!=set(modes) for r in rows):
        raise ValueError("Missing source")
    result = {}
    for m in modes:
        result[m] = {}
        for k,obs in rows[0][m].items():
            if not all(k in r[m] for r in rows):
                continue
            result[m][k] = {name:(sum(r[m][k][name] for r in rows) if name=="n" else
                                    float(np.mean([r[m][k][name] for r in rows]))) for name in obs}
    return result


def run(a):
    torch.set_num_threads(2)
    engine = runtime.Engine(a.model,device=a.device)
    _,deny = bench.templates(a.archive)
    _,sources = bench.local.reference(a.baseline,a.support,a.archive)
    profiles = bench.local.profiles(engine,a.tyc,sources,deny)
    start = time.perf_counter()
    result,note_counts = {},{}
    for sp in ("nit","pjs"):
        scores,_ = getattr(bench.songs,sp+"_inputs")(getattr(a,sp),a.split)
        targets = {r.key:r for r in bench.cache.read(a.data/sp,sp,a.split)}
        if "known" in a.voices:
            profiles["known"],support = vowels.reference(a.data,sp,engine)
            if support&{r.source for r in targets.values()}:
                raise ValueError("Reference leaked into the evaluation")
        data = defaultdict(lambda:defaultdict(list))
        counts = []
        for key,items in scores.items():
            sheet = bench.sheet(items)
            state = engine.preview(sheet)
            if state["lead"]:
                raise ValueError("Unexpected pre-roll")
            signals = {}
            for name in a.voices:
                engine.set_profile(profiles[name])
                pred = engine.prepare(sheet,state,variation=a.variation,seed=a.seed)
                y = engine.synthesize(pred,seed=a.seed)
                signals[name] = ac.analyze(np.pad(y,(0,-len(y)%(4*HOP))),version=ac.REFINED)
                signals[name+"_input"] = pred.controls
            # Reference annotations only enter here, after rendering.
            row = targets[key]
            signals["human"] = row.frames
            regs = list(intervals(row,items,engine.timing.predict(items),len(pred.controls)))
            points = phrases.landmarks(row.frames,items)
            counts.append((len(regs),len(items)))
            for tag,x in signals.items():
                for meter,samples in changes(x,regs).items():
                    data[tag][meter].extend(samples)
                for meter,samples in phrases.measure(x,points).items():
                    data[tag][meter].extend(samples)
            print(sp,key,len(regs),round(time.perf_counter()-start,2),flush=True)
        result[sp] = compare(data)
        note_counts[sp] = dict(songs=len(counts),notes=sum(v[1] for v in counts),cores=sum(v[0] for v in counts))
    if sum(z["songs"] for z in note_counts.values())!={"valid":19,"test":21}[a.split]:
        raise ValueError("Incomplete song panel")
    return dict(format="utvocal.svs.dynamics.v1",model=sha256(a.model/artifact.MANIFEST),
                script=sha256(Path(__file__)),sources={sp:sha256(a.data/sp/"index.json") for sp in result},
                split=a.split,variation=a.variation,seed=a.seed,credit=bench.paired_voice.CREDIT,
                regions=note_counts,results=result,balanced=reduce(list(result.values())),
                phrasing=sha256(Path(phrases.__file__)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,default in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs",tyc="data/tyc",
          archive="data/raw/tyc-study/unofficial.zip",baseline="outputs/initial/A/original-A.json",
          support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--seed",type=int,default=421)
    p.add_argument("--variation",type=float,default=0.)
    p.add_argument("--voices",nargs="+",choices=("known","generic","single","all"),default=["all"])
    p.add_argument("--split",choices=("valid","test"),default="valid")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or len(a.voices)!=len(set(a.voices))
            or any(a.out.resolve().is_relative_to(k.resolve()) for k in (a.model,a.data,a.nit,a.pjs,a.tyc))):
        p.error("Use separate conditions and a new report outside all input folders")
    report = run(a)
    score_commands.save_report(a.out,report)
    for tag,stats in report["balanced"].items():
        print(tag,*[round(stats[k]["sung"],3) for k in ("env10","env80","level10","level80","pitch_am")])
