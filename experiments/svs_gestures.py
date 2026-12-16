"""Score-only singing audit of attacks, releases, connected jumps and vibrato.

Differences are measured inside individual notes or across one written
transition. They are insensitive to global tuning or octave offsets. Keep the
separate absolute-cents evaluation, including its tails, alongside this one.
"""
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import svs_singing as singing
from utvocal import score_commands
from utvocal.dsp import SR
from utvocal.provenance import sha256
from utvocal.svs import musicianship as mu,interpretation as ip


def periodic(t,values):
    """Independent 10 ms periodicity estimate, returned as (depth, Hz).

    Include straight or sliding holds with zero depth. Fit a constant and
    linear trend first. Only accept a repeated event in both halves.
    """
    if len(t)<32 or np.ptp(t)<.38 or not np.isfinite(values).all():
        raise ValueError("Use a covered sustained note")
    z = t-t.mean()
    basis = np.column_stack([np.ones(len(t)),z])
    q = np.linalg.qr(basis)[0]
    residual = values-q@(q.T@values)
    power = residual@residual
    if power<25.*len(t):
        return 0.,0.
    rates = np.arange(3.5,8.51,.1)
    phase = 2*np.pi*rates[:,None]*z
    g = np.stack([np.cos(phase),np.sin(phase)],-1)
    h = g-q@(q.T@g)
    coefs = np.linalg.pinv(h)@residual
    signal = (h@coefs[...,None])[...,0]
    loss = ((residual-signal)**2).sum(-1)
    i = int(np.argmin(loss))
    depth = float(np.linalg.norm(coefs[i]))
    if depth<18. or rates[i]*np.ptp(t)<2. or loss[i]>.5*power:
        return 0.,0.
    for idx in np.array_split(np.arange(len(t)),2):
        a,b = residual[idx],signal[i,idx]
        if a@b<.25*(b@b):
            return 0.,0.
    return depth,float(rates[i])


def gestures(song,curves):
    _,t,_,starts,stops = singing.regions(song)
    midi = np.asarray([u.note.midi for u in song.units])
    joined = np.r_[False,starts[1:]==stops[:-1],False]
    signals = np.stack([song.target,*[song.measure(p) for p in curves.values()]]).astype(float)
    groups = defaultdict(list)
    def window(a,b):
        i,j = np.searchsorted(t,(a,b))
        if j-i>=3:
            return np.median(signals[:,i:j],1)
    def event(name,l,r):
        if l is not None and r is not None:
            groups[name].append(r-l)
    for i,(a,b) in enumerate(zip(starts,stops,strict=True)):
        if b-a>=.25*SR:
            if not joined[i]:
                event("attack",window(a+.015*SR,a+.080*SR),window(a+.135*SR,a+.205*SR))
            if not joined[i+1]:
                event("release",window(b-.205*SR,b-.135*SR),window(b-.080*SR,b-.015*SR))
        if joined[i] and min(b-a,a-starts[i-1])>=.09*SR:
            old,new = window(a-.080*SR,a-.020*SR),window(a+.020*SR,a+.080*SR)
            event("connected",old,new)
            if abs(midi[i]-midi[i-1])>=3:
                event("leap",old,new)
        if b-a>=.70*SR:
            lo,hi = a+.16*SR,min(a+.80*SR,b-.10*SR)
            j,k = np.searchsorted(t,(lo,hi))
            if k-j>=max(32,.8*(hi-lo)/(.01*SR)) and t[k-1]-t[j]>=.38*SR:
                groups["hold"].append([periodic((t[j:k]-lo)/SR,y[j:k]) for y in signals])
    results = {}
    for n,key in enumerate(curves,1):
        out = {}
        for event_name,values in groups.items():
            x = np.asarray(values)
            ref,pred = x[:,0],x[:,n]
            if event_name=="hold":
                target = ref[:,0]>0.
                called = pred[:,0]>0.
                hit = target&called
                z = dict(n=len(ref),positive=int(target.sum()),called=int(called.sum()),hit=int(hit.sum()),
                         depth_error=float(abs(ref[:,0]-pred[:,0]).mean()),
                         real=float(ref[:,0].mean()),planned=float(pred[:,0].mean()))
                if hit.any():
                    z["rate_error"] = float(abs(ref[hit,1]-pred[hit,1]).mean())
            else:
                large = abs(ref)>=20.
                right = (np.sign(ref)==np.sign(pred))&(abs(pred)>=10.)
                z = dict(n=len(ref),clear=int(large.sum()),right=int((right&large).sum()),
                         change_error=float(np.mean(abs(ref-pred))),
                         real=float(np.mean(abs(ref))),planned=float(np.mean(abs(pred))))
            out[event_name] = z
        results[key] = out
    return results


def aggregate(rows):
    summary = {}
    for k in sorted(set().union(*rows)):
        g = [r[k] for r in rows if k in r]
        result = {}
        for stat in sorted(set().union(*g)):
            vals = [r[stat] for r in g if stat in r]
            result[stat] = sum(vals) if type(vals[0]) is int else float(np.mean(vals))
        summary[k] = result
    return summary


def run(a):
    torch.set_num_threads(a.threads)
    if len(a.model)!=1 or not a.performance:
        raise ValueError("Select one validated score stage and one or more performance candidates")
    voice,meta = singing.pitch_stage(a.model[0],a.device)
    models,proof = dict(neural=voice),{}
    for folder in a.performance:
        net,selection = ip.selected(folder)
        if selection["data"]!=meta["data"] or folder.name in proof:
            raise ValueError("Different training set or duplicate performance candidate")
        proof[folder.name] = selection
        performer = mu.Performer(net,a.device)
        for amount in a.depth:
            name = folder.name+"@"+str(amount)
            if name in models:
                raise ValueError("Repeated expressive control")
            models[name] = ip.Interpretation(performer,voice,ip.Amounts(a.center,amount),phrasing=a.cadence)
    groups = defaultdict(list)
    seen = set()
    for singer,song in singing.songs(a):
        if (singer,song.name) in seen:
            raise ValueError("Duplicated performance")
        seen.add((singer,song.name))
        curves = dict(singing.predictions(song,models))
        groups[singer].append(gestures(song,curves))
    if (len(groups),len(seen))!={"valid":(2,19),"test":(2,21),"external":(22,109)}[a.split]:
        raise ValueError("Incomplete evaluation set")
    keys = next(iter(groups.values()))[0].keys()
    summaries = [{k:aggregate([r[k] for r in g]) for k in keys} for g in groups.values()]
    means = {k:aggregate([s[k] for s in summaries]) for k in keys}
    if a.split=="external":
        from experiments import kodoku_data
        source = dict(credits=[kodoku_data.CREDIT],data=sha256(a.held/"index.json"))
    else:
        source = dict(credits=[singing.jp.nit.CREDIT,singing.jp.pjs.CREDIT],
                      data=[sha256(a.data/sp/"index.json") for sp in ("nit","pjs")])
    return dict(format="utvocal.svs.gestures.v1",score=meta,source=source,performance=proof,split=a.split,
                center=a.center,cadence=a.cadence,singers=len(groups),songs=len(seen),
                script=sha256(Path(__file__)),balanced=means)


if __name__=="__main__":
    p = singing.parser()
    a = p.parse_args()
    if (not a.performance or a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(q.resolve()) for q in
                   (a.data,a.nit,a.pjs,a.held,*a.model,*a.performance))):
        p.error("Use a performance network and a fresh aggregate report")
    doc = run(a)
    score_commands.save_report(a.out,doc)
    for name,items in doc["balanced"].items():
        print(name,*[round(items[k]["change_error"],1) for k in ("attack","release","connected","leap")],
              {k:round(v,2) for k,v in items["hold"].items()})
