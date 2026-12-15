"""Probe false short periods caused by nearby autocorrelation minima."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import butter,sosfiltfilt

from experiments.bandwidth_probe import excerpts
from experiments.prepare_pitch import meters
from utvocal import periodicity as estimator
from utvocal.dsp import HOP,SR
from utvocal.provenance import sha256


RADII = (0.,.05,.125,.25)
LOW = butter(6,3500,fs=SR,output="sos")


def fixture(f,style,ratio,seed,*,motion=False,length=24000):
    rng = np.random.default_rng(seed)
    t = np.arange(length)/SR
    cents = (78*np.sin(2*np.pi*5.1*t)+145*(t-.25)) if motion else np.zeros(len(t))
    hz = f*2**(cents/1200)
    phase = hz.cumsum()*(2*np.pi/SR)
    low = np.sin(phase+rng.uniform(0,2*np.pi))
    if style=="stack":
        for j in range(2,7):
            low += np.sin(j*phase+rng.uniform(0,2*np.pi))*.8/j
    high = np.zeros(len(phase))
    center = rng.uniform(4200.,11100.)
    for order in range(max(7,int((center-980)/f)),int((center+980)/f)+2):
        high += np.sin(order*phase+rng.uniform(0,2*np.pi))
    def rms(x):
        return x/np.sqrt(np.mean(x*x))
    return (.1*(rms(low)+ratio*rms(high))+.0001*rng.standard_normal(len(t))).astype("f"),hz


def observe(x,target,indices,reference):
    frames = np.lib.stride_tricks.sliding_window_view(x,estimator.WINDOW)
    windows = frames[indices-estimator.WINDOW//2]
    cmnd = estimator.valleys(windows)
    values = {}
    for radius in RADII:
        hz,confidence = estimator.select(*cmnd,radius=radius)
        y = 1200*np.log2(hz/440.)
        y[confidence<=.4] = np.nan
        values[str(radius)] = y
    keep = np.isfinite(target)
    ratings = {k:np.abs(y[keep]-target[keep]) for k,y in values.items()}
    return dict(reference=reference,n=len(target),usable=int(keep.sum()),errors=ratings)


def analytic(seed,holdout=False):
    rows = []
    f0 = np.geomspace(89.,733.,13) if holdout else np.geomspace(91.,690.,12)
    for f in f0:
        for j,style in enumerate(("fundamental","stack")):
            for motion in (True,False):
                for ratio in ((.015,.085,.31) if holdout else (0.,.04,.15,.45)):
                    key = seed+int(f)*61+j*11+int(motion)
                    x,hz = fixture(f,style,ratio,key,motion=motion)
                    idx = np.arange(5*HOP,len(x)-5*HOP+1,2*HOP)
                    target = 1200*np.log2(hz[idx]/440.)
                    r = observe(x,target,idx,"analytic")
                    rows.append(dict(**r,source=style,motion=motion,ratio=ratio,hz=f,seed=key))
    return rows


def real(data):
    # Reference from a fixed-support difference and a normalized correlation
    # tracker after low-pass filtering. Do not treat agreement as ground truth.
    rows = []
    for entry,start,x in excerpts(data,32):
        if entry["mode"]!="auto" or entry["family"].startswith("generated/"):
            continue
        curves = meters(sosfiltfilt(LOW,x))
        idx = np.arange(len(curves))*2*HOP+SR//40
        target = curves.mean(1)
        target[abs(curves[:,0]-curves[:,1])>35.] = np.nan
        record = observe(x,target,idx,"lowband_consensus")
        rows.append(dict(**record,source=entry["family"].split("/")[0],clip=entry["source_sha256"],start=start))
    return rows


def stats(errors,base):
    good = np.isfinite(errors)
    paired = good&np.isfinite(base)
    better = (base>50)&(errors<=50)
    worse = (base<=50)&(errors>50)
    def percentile(q):
        return float(np.percentile(errors[good],q)) if good.any() else None
    return dict(count=len(errors),identified=int(good.sum()),hits=int((errors<=50).sum()),
                above_octave=int((errors>1150).sum()),median=percentile(50),p95=percentile(95),
                mean=float(errors[good].mean()) if good.any() else None,
                changed=int((paired&(errors!=base)).sum()),fixed=int(better.sum()),lost=int(worse.sum()))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
        if row["reference"]=="analytic":
            groups["moving" if row["motion"] else "constant"].append(row)
            groups["ratio/"+str(row["ratio"])].append(row)
    table = {}
    for label,items in groups.items():
        values = {k:np.concatenate([r["errors"][k] for r in items]) for k in items[0]["errors"]}
        measures = {k:stats(e,values["0.0"]) for k,e in values.items()}
        table[label] = dict(clips=len(items),frames=sum(r["n"] for r in items),metrics=measures)
    return table


def compress(row):
    errors = row["errors"]
    return dict(**{k:v for k,v in row.items() if k!="errors"},
                metrics={k:stats(e,errors["0.0"]) for k,e in errors.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path)
    p.add_argument("--holdout",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.out.exists() or (args.data and args.out.resolve().is_relative_to(args.data.resolve())):
        p.error("Use a fresh report outside the data")
    rows = analytic(47851 if args.holdout else 31275,args.holdout)
    if args.data:
        rows += real(args.data)
    table = summarize(rows)
    info = dict(holdout=args.holdout,numpy=np.__version__,estimator=sha256(Path(estimator.__file__)),
                script=sha256(Path(__file__)),corpus=sha256(args.data/"corpus.json") if args.data else None,
                summary=table,cases=[compress(r) for r in rows])
    for k,section in table.items():
        print(k,[(r["count"],r["hits"],r["fixed"],r["lost"],round(r["mean"],3))
                 for r in section["metrics"].values()])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(info,stream,indent=2,allow_nan=False)
