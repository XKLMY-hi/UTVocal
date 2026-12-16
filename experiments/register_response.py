"""Cross task and leave-register-out scoring for the optional register response.

Keep the global five-vowel code fixed. The measured independent query pitch
is provided to the common observation operator, never to the fit. All
reference and query recordings are from disjoint VocalSet exercises.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import frequency_data as fd
from utvocal.joint import profile, register_response as rr, tract as tr
from utvocal.provenance import sha256


STRENGTHS = (.25,1.,4.,16.)
FORMAT = "utvocal.joint.register_response.study.v1"


def classify(x,ref):
    d = np.mean(abs(x[:,None]-ref[None]),axis=-1)
    if d.shape!=(tr.K,tr.K) or not np.isfinite(d).all():
        raise ValueError("Need a complete five-way query")
    return ((d.diagonal()==d.min(1)) & ((d==d.min(1,keepdims=True)).sum(1)==1))


def surface(field,model,note):
    notes = np.broadcast_to(tr.checked(note),(tr.K,))
    v = np.arange(tr.K)
    if isinstance(model,profile.Profile):
        return field.predict(notes,v,model.code)
    offset = model.offset(notes)[v,v]
    return field.predict(notes,v,model.profile.code+offset)


def fit(field,stamp,group,target,hidden,strengths):
    a,v = np.where(group.count>0)
    take = a!=target
    if hidden is not None:
        take &= v!=hidden
    a,v = a[take],v[take]
    if not len(a) or target in a or (hidden is not None and hidden in v):
        raise ValueError("Missing or contaminated support")
    pitch,measure = group.pitch[a,v],group.env[a,v]
    ev = field.collect(pitch,v,measure)
    base = profile.Profile(stamp,tuple(map(int,ev.count)),field.solve(ev))
    out = dict(static=base)
    for strength in strengths:
        out[str(strength)] = rr.fit(field,base,pitch,v,measure,strength,transfer=hidden is not None)
    return out


def benchmark(field,digest,panel,strengths):
    rows = []
    for name,(first,second) in panel.items():
        for side,(bank,query) in enumerate(((first,second),(second,first))):
            for index in query.complete:
                if np.count_nonzero(bank.count[np.arange(len(bank.count))!=index].sum(1))<2:
                    continue
                pitch,actual = query.pitch[index],tr.zero_gain(query.env[index])
                keys = ("static",*map(str,strengths))
                full = fit(field,digest,bank,index,None,strengths)
                missing = [fit(field,digest,bank,index,j,strengths) for j in range(tr.K)]
                for key in keys:
                    known = surface(field,full[key],pitch)
                    unknown = np.stack([surface(field,m[key],pitch)[v] for v,m in enumerate(missing)])
                    for count,y in ((5,known),(4,unknown)):
                        scores = classify(y,actual)
                        rows.append(dict(speaker=name,side=side,index=int(index),method=key,n=count,
                                         hits=int(scores.sum()),db=float(abs(y-actual).mean()*tr.DB)))
    if set(r["speaker"] for r in rows)!=set(panel):
        raise ValueError("Empty singer benchmark")
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"],r["n"]].append(r)
    summary = {}
    for (tag,n),group in groups.items():
        singers = sorted({r["speaker"] for r in group})
        means = [np.mean([r["db"] for r in group if r["speaker"]==s]) for s in singers]
        summary[tag+"/"+str(n)] = dict(singers=len(singers),total=len(group)*tr.K,
                                       correct=sum(r["hits"] for r in group),mean=float(np.mean(means)))
    return summary


def run(a):
    field,info = tr.Field.load(a.field)
    stamp = sha256(a.field)
    if not field.harmonic or info["vocalset"]["panel"]!=sha256(a.dev):
        raise ValueError("Mismatched frequency field and training split")
    proof = dict(script=sha256(Path(__file__)),field=stamp,panel=sha256(a.dev),
                 code={m.__name__:sha256(Path(m.__file__)) for m in (fd,rr,tr,profile)})
    start = time.perf_counter()
    if a.valid:
        valid = json.loads(a.valid.read_text(encoding="utf8"))
        if (valid.get("format")!=FORMAT or valid["proof"]!=proof or valid["split"]!="valid"
                or valid["precision"] not in STRENGTHS):
            raise ValueError("Reproduce the frozen development study first")
        choices = (valid["precision"],)
        data,split = a.reserved,"test"
    else:
        choices = STRENGTHS
        data,split = a.dev,"valid"
    panel = fd.read_vocal(data,split)
    rows = benchmark(field,stamp,panel,choices)
    summary = aggregate(rows)
    def loss(x):
        return np.mean([summary[str(x)+"/"+n]["mean"] for n in "45"])
    selected = min(choices,key=loss)
    return dict(format=FORMAT,proof=proof,split=split,query_panel=sha256(data),
                validation=sha256(a.valid) if a.valid else None,precision=selected,summary=summary,
                seconds=time.perf_counter()-start,rows=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("field","dev","out","valid","reserved"):
        p.add_argument("--"+label,type=Path,required=label not in ("valid","reserved"))
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".json" or bool(a.valid)!=bool(a.reserved):
        p.error("Use a fresh output and pair --valid with --reserved")
    report=run(a)
    print(report["split"],report["precision"],report["summary"],flush=True)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False)
