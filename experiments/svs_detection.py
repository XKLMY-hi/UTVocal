"""Separate pitch coverage from pitch deviation in the locked singing benchmark.

This is a descriptive sensitivity analysis of existing JSON reports. There
are no new predictions and no change to the original loss. Each output has
its own detected windows. Their intersection cannot be recovered from counts.
"""
import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from experiments import compare_svs_songs as paired, svs_score_audio as bench
from utvocal.provenance import sha256
from utvocal.score_commands import save_report


CAP = 200.
SINGERS = ("nit","pjs")


def observed(row):
    n,m = row["n"],row["measured"]
    if type(n)!=int or type(m)!=int or not 0<m<=n:
        raise ValueError("Need at least one observation per eligible song and region")
    error = (n*row["penalty"]-(n-m)*CAP)/m
    if not -1.e-7<=error<=CAP+1.e-7:
        raise ValueError("Impossible measured error for the benchmark cap")
    return (n-m)/n,max(0.,min(CAP,error))


def decompose(a,b):
    """Exact symmetric decomposition of (1-missing)*error + CAP*missing."""
    if a["n"]!=b["n"]:
        raise ValueError("Changed reference windows")
    u,x = observed(a)
    v,y = observed(b)
    measured = (1.-.5*(u+v))*(x-y)
    coverage = (CAP-.5*(x+y))*(u-v)
    gain = a["penalty"]-b["penalty"]
    if not math.isclose(gain,measured+coverage,abs_tol=1.e-6):
        raise ValueError("Inconsistent decomposition")
    return dict(gain=gain,coverage_component=coverage,error_component=measured,
                detected_gain=x-y,coverage_points=100.*(u-v),half_penalty_gain=gain-100.*(u-v))


def summarize(groups,left,right):
    rows = []
    for singer in SINGERS:
        songs = []
        for r in groups[singer]:
            a,b = r[left]["reference"],r[right]["reference"]
            if a.keys()!=b.keys() or "all" not in a:
                raise ValueError("Different reference regions")
            songs.append({part+"."+metric:value for part in a
                          for metric,value in decompose(a[part],b[part]).items()})
        rows.append(songs)
    return paired.paired(rows)


def audit(classic,control,model,exchange):
    inputs = [classic,control,model,exchange]
    c,r,m,x = [json.loads(p.read_bytes()) for p in inputs]
    if ([(v["renderer"],v["pitch"]) for v in (c,r,m)]!=
            [("classic","rule"),("svs","rule"),("svs","model")] or
            any(v["script"]!=sha256(Path(bench.__file__)) or not v["independent_score"] or
                v["reference_pitch_supplied"] for v in (c,r,m)) or
            r["model"]!=m["model"] or x["model"]!=m["model"] or x["tools"]!=c["tools"] or
            x["format"]!="utvocal.svs.exchange.v1" or x["sources"]!=m["source"] or
            x["split"]!=m["split"] or x["notes"]!=m["notes"] or not x["joint_pitch"] or
            x["reference_used_for_synthesis"] or x["protocol"][bench.__name__]!=m["script"]):
        raise ValueError("Mismatched reports or synthesis conditions")
    paired.difference(c,r)
    paired.difference(r,m)
    groups = {s:[] for s in SINGERS}
    for singer in SINGERS:
        for a,b,d,e in zip(*(v["results"][singer]["songs"] for v in (c,r,m,x)),strict=True):
            if (any(e[k]!=d[k] for k in ("key","score","notes")) or
                    any(d[k]!=e["arms"]["svs"][k] for k in ("reference","adherence","held","vowels"))):
                raise ValueError("Replayed automatic synthesis metrics differ")
            groups[singer].append(dict(classic_rule=a,svs_rule=b,svs=d,
                                       shared=e["arms"]["classic_pitch_accent"]))
    results = {a+" -> "+b:summarize(groups,a,b) for a,b in
               (("classic_rule","svs"),("classic_rule","svs_rule"),("svs_rule","svs"),("shared","svs"))}
    return dict(format="utvocal.svs.detection.v1",split=m["split"],cap=CAP,
                script=sha256(Path(__file__)),inputs=[sha256(p) for p in inputs],
                draws=paired.ITERATIONS,seed=paired.SEED,model=m["model"],results=results,
                detected="Each arm on its own detected windows. Descriptive, not a common subset.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("classic","control","model","exchange"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix!=".json":
        parser.error("Choose a new JSON report")
    report = audit(args.classic,args.control,args.model,args.exchange)
    save_report(args.out,report)
    for label,terms in report["results"].items():
        print(label,{k:round(v["gain"],3) for k,v in terms.items() if k.startswith("all.")})
