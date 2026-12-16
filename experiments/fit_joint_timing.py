"""Fit ordinary CV duration separately from placement relative to the beat.

Only NIT and PJS training songs are admitted. The written score determines all
inference inputs. Exclude a preceding recorded closure from ordinary-duration
fits, since the current score parser does not model Japanese gemination.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import attack_alignment as match
from utvocal import articulation as art
from utvocal.provenance import sha256


SOURCES = ("nit","pjs")
FORMAT = "utvocal.attack_clock.v1"
RIDGE = (15.,60.,240.)


def summary(rows):
    if ({r.singer for r in rows} != set(SOURCES) or any(r.split!="train" for r in rows)
            or len({(r.singer,r.song) for r in rows}) != len(rows)):
        raise ValueError("Only distinct training songs from NIT and PJS are allowed")
    records = []
    for r in rows:
        offsets = r.milliseconds
        center = np.median(offsets[:,1])
        for k,(a,b),closure in zip(r.labels,offsets,r.closure,strict=True):
            records.append((r.singer,r.song,k,bool(closure),b-a,b-center,b))
    return records


def centers(rows,shrink=3.):
    """Shrink sparse singer-specific statistics toward a manner-of-articulation median."""
    evidence = summary(rows)
    medians,counts = {},{}
    for src in SOURCES:
        records = [v for v in evidence if v[0]==src and not v[3]]
        anchors = np.median([v[6] for v in records])
        center,index = [],{}
        for k in art.INITIALS:
            own = [v for v in records if v[2]==k]
            pool = [v for v in records if art._manner(v[2])==art._manner(k)]
            if not pool:
                raise ValueError("No examples for a manner")
            songs = len({v[1] for v in own})
            w = songs/(songs+shrink)
            typical = np.median([v[4:6] for v in pool],axis=0)
            local = np.median([v[4:6] for v in own],axis=0) if own else typical
            width,delta = w*local+(1.-w)*typical
            b = anchors+delta
            center.append((b-width,b))
            index[k] = dict(ordinary=len(own),songs=songs,closure=sum(
                v[0]==src and v[2]==k and v[3] for v in evidence),
                median=float(local[0]) if own else None,estimate=float(width))
        medians[src] = np.asarray(center)
        counts[src] = index
    return np.mean(list(medians.values()),axis=0),counts


def design(rows,typical):
    parts = []
    count = Counter(r.singer for r in rows)
    for sample in rows:
        idx = [art.INITIALS.index(k) for k in sample.labels]
        err = sample.milliseconds-typical[idx]
        feat = art.design(sample.items)
        x = (feat-feat.mean(0))[sample.select]
        use = (sample.labels!="") & ~sample.closure
        base = sample.milliseconds[:,1]
        good = ~sample.closure
        if not good.any():
            raise ValueError("Need at least one ordinary mora in a song")
        offset = err[:,1]-np.median(err[good,1])
        width = err[:,1]-err[:,0]
        if use.any():
            width = width-np.median(width[use])
        weights = np.stack([use/max(1,int(use.sum())),good/int(good.sum())],1)/count[sample.singer]
        if not np.isfinite(base).all():
            raise ValueError("Invalid observations")
        parts.append((x,np.column_stack((width,offset)),weights))
    return tuple(np.vstack(z) for z in zip(*parts,strict=True))


def robust(x,y,balance,ridge,huber):
    if (len(x)!=len(y) or y.shape!=balance.shape or not np.isfinite(y).all()
            or not (balance>=0).all() or balance.sum()<=0 or min(ridge,huber)<=0):
        raise ValueError("Invalid weighted fit")
    balance = balance/balance.mean()
    w = balance
    for _ in range(12):
        a = x.T*w
        theta = np.linalg.solve(a@x+ridge*np.eye(x.shape[1]),a@y)
        w = balance*np.minimum(1.,huber/np.maximum(1.e-8,abs(y-x@theta)))
    return theta


def combine(width,anchor):
    """Express the duration and vowel clocks as the two standard landmark columns."""
    def pair(d,b):
        return np.column_stack((b-d,b))
    return art.Timing(pair(width.weights[:,1]-width.weights[:,0],anchor.weights[:,1]),
                      pair(width.medians[:,1]-width.medians[:,0],anchor.medians[:,1]))


def variants(rows,base):
    t,counts = centers(rows)
    result = {"old":base}
    x,y,w = design(rows,t)
    fixed = art.Timing(np.zeros_like(base.weights),np.zeros_like(base.medians))
    for ridge in RIDGE:
        d,b = [robust(x,y[:,i],w[:,i],ridge,scale) for i,scale in enumerate((18.,35.))]
        fit = art.Timing(np.column_stack((b-d,b)),t)
        prefix = str(int(ridge))
        result[prefix+"/pooled"] = fit
        result[prefix+"/width"] = combine(fit,base)
        result[prefix+"/beat"] = combine(fit,fixed)
        # Control for changing the assumed global placement of the singer.
        result[prefix+"/neutral"] = art.Timing(fit.weights,t-np.median(t[:,1]))
    return result,counts


def per_song(r,model):
    predicted = model.predict(r.items)[r.select]
    err = (predicted-r.observed)/art.SAMPLES_PER_MS
    dur = err[:,1]-err[:,0]
    cv = r.labels!=""
    dr = abs(dur[cv])
    pmask = r.labels=="p"
    p = dur[pmask]
    song = dict(notes=len(err),initials=int(cv.sum()),p=len(p),p_abs=float(abs(p).sum()),
                p_signed=float(p.sum()),both30=int((abs(err).max(1)<=30.).sum()),
                both60=int((abs(err).max(1)<=60.).sum()),vowel_outliers=int((abs(err[:,1])>100).sum()),
                clipped=int(((predicted[:,1]-predicted[:,0]<=5*art.SAMPLES_PER_MS)&cv).sum()),
                grid=int((abs(r.milliseconds[:,1])<=.1).sum()))
    metrics = dict(mean=float(abs(err).mean()),centered=float(abs(err-np.median(err,0)).mean()),
                   onset=float(abs(err[:,0]).mean()),nucleus=float(abs(err[:,1]).mean()),
                   width=float(dr.mean()) if len(dr) else None)
    return song,metrics


def evaluate(rows,model):
    groups = {}
    for r in rows:
        groups.setdefault(r.singer,[]).append(per_song(r,model))
    def summarize(groups):
        totals = Counter()
        values = []
        for singer in groups:
            by_metric = {}
            for counts,stats in singer:
                totals.update(counts)
                for k,v in stats.items():
                    if v is not None:
                        by_metric.setdefault(k,[]).append(v)
            values.append({k:np.mean(v) for k,v in by_metric.items()})
        # A singer may contribute only isolated vowels. Keep such singers
        # in both landmark scores but never impute a zero consonant error.
        avg = {k:float(np.mean([v[k] for v in values if k in v]))
               for k in sorted(set().union(*(v.keys() for v in values)))}
        width = avg.setdefault("width",None)
        return dict(**totals,**avg,p_mae=totals["p_abs"]/totals["p"] if totals["p"] else None,
                    singers=len(values),with_width=sum("width" in v for v in values),
                    criterion=avg["mean"]+.25*width if width is not None else None)
    return dict(by_singer={k:summarize([v]) for k,v in groups.items()},all=summarize(groups.values()))


def fingerprint(a):
    return dict(training=sha256(Path(__file__)),alignment=sha256(Path(match.__file__)),
                inference=sha256(Path(art.__file__)),scores=sha256(Path(match.source.__file__)),
                source={k:sha256(a.data/k/"index.json") for k in SOURCES},baseline=sha256(a.timing),
                nit=sha256(a.nit/"index.json"),pjs=match.source.pjs.SHA)


def fit(a):
    proof = fingerprint(a)
    rows,train = match.read(a,"train")
    valid,coverage = match.read(a,"valid")
    if ({r.source for r in rows} & {r.source for r in valid}
            or (len(rows),len(valid))!=(87,19)):
        raise ValueError("Overlap or unexpected training split")
    models,counts = variants(rows,art.Timing.load(a.timing))
    results = {name:evaluate(valid,model) for name,model in models.items()}
    best = min(results,key=lambda k:results[k]["all"]["criterion"])
    if proof != fingerprint(a):
        raise ValueError("Inputs changed during the timing study")
    a.out.mkdir(exist_ok=False,parents=True)
    models[best].save(a.out/"timing.json",dict(format=FORMAT,choice=best,proof=proof))
    digest = sha256(a.out/"timing.json")
    repeat = evaluate(valid,art.Timing.load(a.out/"timing.json"))
    if repeat != results[best]:
        raise ValueError("Export changed the model")
    return dict(format=FORMAT,proof=proof,training=train,coverage=coverage,models=results,
                counts=counts,choice=best,sha256=digest)


def test(a):
    doc = json.loads((a.frozen/"validation.json").read_text(encoding="utf8"))
    path = a.frozen/"timing.json"
    if doc["format"]!=FORMAT or doc["proof"]!=fingerprint(a) or sha256(path)!=doc["sha256"]:
        raise ValueError("Expected unchanged timing and source manifests")
    old,new = art.Timing.load(a.timing),art.Timing.load(path)
    rows,info = match.read(a,"test")
    ext = match.held(a.held)
    if len(ext)!=109 or len({r.singer for r in ext})!=22:
        raise ValueError("Incomplete independent onset test")
    if {r.source for r in rows}&{r.source for r in ext}:
        raise ValueError("Repeated audio")
    out = {}
    for name,split in (("test",rows),("external",ext)):
        out[name] = {"old":evaluate(split,old),"selected":evaluate(split,new)}
    majority = [r for r in ext if np.count_nonzero(abs(r.milliseconds[:,1])<=.1)*2>=len(r.select)]
    for label,split in (("snapped",majority),("others",[r for r in ext if
                         np.count_nonzero(abs(r.milliseconds[:,1])<=.1)*2<len(r.select)])):
        if split:
            out[label] = {"old":evaluate(split,old),"selected":evaluate(split,new)}
    return dict(format=FORMAT,proof=doc["proof"],weights=doc["sha256"],coverage=info,choice=doc["choice"],
                external_index=sha256(a.held/"index.json"),results=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","timing","nit","pjs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--frozen",type=Path)
    p.add_argument("--held",type=Path)
    a = p.parse_args()
    roots = (a.data,a.nit,a.pjs,a.held,a.frozen)
    if (a.out.exists() or bool(a.frozen)!=bool(a.held) or (a.frozen and a.out.suffix.lower()!=".json")
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in roots if x)):
        p.error("Choose fresh outputs and use --frozen and --held together")
    report = test(a) if a.frozen else fit(a)
    path = a.out if a.frozen else a.out/"validation.json"
    with path.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False)
