"""Song-paired comparisons for the local independent Japanese score benchmark.

Positive differences always favor the candidate. Resample complete songs
within each of the two fixed singers. Intervals describe variation across
songs in these two voices and cannot establish population-wide preference.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import svs_score_audio as audit
from utvocal.provenance import sha256
from utvocal.score_commands import save_report


ITERATIONS = 10000
SEED = 3461


def values(r):
    """Orient all scores for a positive gain. Use percentage points for rates."""
    s,f,g,v = r["strength"],r["reference"],r["adherence"],r["vowels"]
    result = {"energy_db":-s["db"],"energy_change_db":-s["diff_db"],
              "energy_correlation":s["correlation"],"energy_range_error":-s["range_error"],
              "vowel_hit":100.*v["hit"]/v["total"],"vowel_reject":-100.*v["rejected"]/v["total"]}
    if s["pairs"]:
        result["intensity_direction"] = 100.*s["correct"]/s["pairs"]
    if "gap" in r["held"]:
        result["motion_gap"] = -r["held"]["gap"]
    if r["held"]["eligible"]:
        result["motion_coverage"] = 100.*r["held"]["observed"]/r["held"]["eligible"]
    for prefix,group in (("singer",f),("control",g)):
        for key,z in group.items():
            result[prefix+"_"+key] = -z["penalty"]
            result[prefix+"_"+key+"_within50"] = 100.*z["within50"]/z["n"]
    result["coverage"] = 100.*g["all"]["measured"]/g["all"]["n"]
    return result


def paired(groups,iterations=ITERATIONS):
    if len(groups)!=2:
        raise ValueError("Keep NIT and PJS separate")
    common = set.intersection(*(set().union(*(r.keys() for r in group)) for group in groups))
    rng = np.random.default_rng(SEED)
    out = {}
    for k in sorted(common):
        diff = [np.asarray([r[k] for r in g if k in r],float) for g in groups]
        if any(not np.isfinite(v).all() for v in diff):
            raise ValueError("Invalid observation")
        means = [v.mean() for v in diff]
        draws = [v[rng.integers(len(v),size=(iterations,len(v)))].mean(1) for v in diff]
        lo,hi = np.percentile(np.mean(draws,axis=0),[2.5,97.5])
        all_values = np.concatenate(diff)
        out[k] = dict(gain=float(np.mean(means)),low=float(lo),high=float(hi),songs=len(all_values),
                      wins=int((all_values>0).sum()),ties=int((all_values==0).sum()),
                      nit=float(means[0]),pjs=float(means[1]))
    return out


def difference(a,b):
    """Require paired scores, notes and inclusion masks before subtracting."""
    if any(a[k]!=b[k] for k in ("format","source","split","script","gallery","original_script","notes")):
        raise ValueError("Different measurement sources, score inventory or code")
    groups = []
    for key in ("nit","pjs"):
        x,y = (doc["results"][key]["songs"] for doc in (a,b))
        g = []
        for r,s in zip(x,y,strict=True):
            if (any(r[k]!=s[k] for k in ("score","notes","key")) or
                    any(r["strength"][k]!=s["strength"][k] for k in ("pairs","windows")) or
                    r["held"]["eligible"]!=s["held"]["eligible"] or r["vowels"]["total"]!=s["vowels"]["total"]
                    or {k:v["n"] for k,v in r["reference"].items()}!={k:v["n"] for k,v in s["reference"].items()}):
                raise ValueError("Changed pairing or missing target")
            v,w = values(r),values(s)
            g.append({k:w[k]-v[k] for k in v.keys()&w.keys()})
        groups.append(g)
    return paired(groups)


def compare(paths):
    inputs,proof = {},{}
    for p in paths:
        j = json.loads(p.read_bytes())
        if (j["format"]!="utvocal.svs.score_audio.v2" or j["script"]!=sha256(Path(audit.__file__))
                or not j["independent_score"] or j["reference_pitch_supplied"] or p.stem in inputs):
            raise ValueError("Expected current score-only comparisons with distinct names")
        inputs[p.stem] = j
        proof[p.stem] = dict(sha256=sha256(p),model=j["model"],renderer=j["renderer"],pitch=j["pitch"])
    if len(inputs)<2:
        raise ValueError("At least two systems are required")
    results = {}
    for i,(name,base) in enumerate(inputs.items()):
        for candidate,other in list(inputs.items())[i+1:]:
            results[name+" -> "+candidate] = difference(base,other)
    return dict(format="utvocal.svs.paired_songs.v1",split=j["split"],script=sha256(Path(__file__)),
                reports=proof,draws=ITERATIONS,seed=SEED,positive="candidate_is_better",
                grouping="equal artists, paired resampling of songs per artist",results=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".json":
        p.error("Use a fresh comparison report")
    report = compare(a.reports)
    save_report(a.out,report)
    for label,metrics in report["results"].items():
        print(label)
        for k in ("singer_all","singer_legato","singer_leap","control_all","energy_correlation",
                  "intensity_direction","motion_gap","vowel_hit","coverage"):
            if k in metrics:
                print(k,*[round(metrics[k][s],3) for s in ("gain","low","high","wins","songs")])
