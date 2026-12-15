"""Off-grid narrow and broad resonances, outside the original Gaussian fixtures."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.factorial_pitch import centered
from experiments.fit_envelope import variants
from experiments.target_envelope import FilteredCarrier
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR


NOTES = (129.3,177.45,216.,275.6,354.,433.8,576.7,729.3)


def response(f, peaks, width, gain, slope):
    # Log-magnitude sum of peak and notch responses, not tied to a real singer.
    delta = (f[:,None]-peaks)/width
    return slope*np.log2(f/500)+(gain/(1+delta**2)).sum(1)


def fixture(hz,params,seed):
    bins = np.arange(1,int(7500/hz)+1)*hz
    y = 10**(response(bins,*params)/20)
    phases = np.random.default_rng(seed).uniform(0,2*np.pi,len(y))
    t = np.arange(12*SR//50)/SR
    x = (y*np.sin(2*np.pi*t[:,None]*bins+phases)).sum(1)
    return (x*.08/np.sqrt(np.mean(x*x))).astype("float32")


def batch(rng,wide):
    peaks = rng.uniform([275,1050,2390,3100,1800],[760,1890,2900,3850,3150])
    gain = rng.uniform([9,10,6,6,-12],[21,18,15,12,-3])
    width = rng.uniform(140,380,5) if wide else rng.uniform(40,132,5)
    return peaks,width,gain,rng.uniform(-12,-2)


@torch.inference_mode()
def measure(n,wide):
    rng = np.random.default_rng(8023)
    carrier = FilteredCarrier(True)
    data = defaultdict(list)
    errors = []
    for i in range(n):
        params = batch(rng,wide)
        profiles = defaultdict(list)
        for src in NOTES:
            x = fixture(src,params,98276+i)
            p = ac.analyze(x)
            est = 440*2**(np.median(p[10:-10,ac.PITCH])/1200)
            errors.append(abs(1200*np.log2(est/src)))
            for key,v in variants(x,p,reduced=True):
                profiles[key].append(v[10:-10].mean(0))
        for target in NOTES:
            h = torch.full((len(NOTES),1,1),target,dtype=torch.float32)
            f = np.arange(target,4000.01,target)
            truth = centered(response(f,*params))
            for k,rows in profiles.items():
                if k not in ("linear","cubic_0.1","smooth_250_0.03","local_0.075","local_0.15"):
                    continue
                p = torch.tensor(np.stack(rows))[:,None,:]
                for rule in (("point","power") if k=="local_0.075" else ("point",)):
                    carrier.rule = rule
                    value = centered(carrier.profile(p,h)[:,0,:len(f)].numpy()*20/np.log(10.))
                    diff = abs(value-truth).mean(1)
                    same = NOTES.index(target)
                    data[k+"/"+rule].append(dict(case=i,target=target,sd=float(value.std(0).mean()),
                        matched=float(diff[same]),cross=float(np.delete(diff,same).mean())))
    summary = {}
    for key,rows in data.items():
        summary[key] = {k:float(np.mean([row[k] for row in rows])) for k in ("sd","matched","cross")}
        summary[key]["p95_cross"] = float(np.percentile([r["cross"] for r in rows],95))
    return dict(summary=summary,rows=data,estimator_misses=sum(float(e)>50 for e in errors),count=len(errors))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cases",type=int,default=20)
    args = parser.parse_args()
    if args.out.exists() or args.cases < 1:
        parser.error("Use a new report path and positive count")
    torch.set_num_threads(1)
    panels = {}
    for name in ("narrow","wide"):
        result = measure(args.cases,name=="wide")
        print(name,result["estimator_misses"],"/",result["count"])
        for k,row in result["summary"].items():
            print(k,np.round(list(row.values()),3))
        panels[name] = result
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(notes=NOTES,seed=8023,panels=panels),f,indent=2,allow_nan=False)
