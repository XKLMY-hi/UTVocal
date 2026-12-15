"""Paired waveform measurements when the model and the feature extractor may both change.

Unlike a residual-only experiment, the target here is the same raw recording.
Cached controls, voiced masks and residual targets may legitimately differ.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import generalization_v2 as general
from experiments.pair_residual import describe
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


FIELDS = ("family","style","mode","source","offset","native_rate","samples","input_sha256","reference_sha256")
LOWER = ("spectral_convergence","shape_tv","contour_l1","gain_error_db","t10_error_ms",
         "t50_error_ms","t90_error_ms","centroid_error_hz","flatness_error")
MEASURES = LOWER+("snr_db","peak")
SHIFTS = ("0","-100","100")


def match(before,after):
    if not before or len(before)!=len(after):
        raise ValueError("Different or empty panels")
    used = set()
    for left,right in zip(before,after,strict=True):
        if any(left[k]!=right[k] for k in FIELDS) or left["source"] in used:
            raise ValueError("Waveform panel changed or repeated recording")
        used.add(left["source"])
        edits = set(SHIFTS) if left["mode"]=="auto" else set()
        for r in (left,right):
            if (set(r["edits"])!=edits or not np.isfinite(r["gain_error"]) or r["gain_error"]>1e-5):
                raise ValueError("Invalid edits")
            for q in r["edits"].values():
                if (min(q.values())<0 or q["hits"]+q["octave"]+q["missed"]>q["eligible"]
                        or q["extra"]>q["originally_undetected"]):
                    raise ValueError("Invalid pitch counts")
        for shift in edits:
            a,b = left["edits"][shift],right["edits"][shift]
            for k in ("eligible","originally_undetected"):
                if a[k]!=b[k]:
                    raise ValueError("Reference pitch denominator changed")


def compare(before,after,*,repeats=5000):
    match(before,after)
    groups = defaultdict(list)
    for j,row in enumerate(before):
        groups[row["family"]].append(j)
        if "/" in row["family"]:
            groups[row["family"].split("/")[0]].append(j)
    result = {}
    for name,ids in sorted(groups.items()):
        family = defaultdict(list)
        for i,j in enumerate(ids):
            family[before[j]["family"]].append(i)
        # Preserve recording counts and singer / source balance on every draw.
        rng = np.random.default_rng(49481)
        selection = np.concatenate([rng.choice(idx,(repeats,len(idx))) for _,idx in sorted(family.items())],1)
        def values(rows,field):
            return np.asarray([rows[j]["systems"]["full"][field] for j in ids],float)
        metrics = {k:describe(values(before,k),values(after,k),selection) for k in MEASURES}
        def over(rows):
            return int((values(rows,"peak")>1).sum())
        pitch = {}
        if before[ids[0]]["edits"]:
            for shift in SHIFTS:
                def sum_pitch(rows,k):
                    return sum(rows[i]["edits"][shift][k] for i in ids)
                old,new = ({k:sum_pitch(rows,k) for k in rows[ids[0]]["edits"][shift]} for rows in (before,after))
                count = old["eligible"]
                # Clip bootstrap ratios. A resampled batch can be entirely unvoiced.
                denom = np.array([before[i]["edits"][shift]["eligible"] for i in ids])[selection].sum(1)
                delta = np.array([after[i]["edits"][shift]["hits"]-before[i]["edits"][shift]["hits"]
                                  for i in ids])[selection].sum(1)
                keep = denom>0
                pitch[shift] = dict(old=old,new=new,nonempty_draws=int(keep.sum()),
                    delta=(new["hits"]-old["hits"])/count if count else None,
                    bootstrap_95=np.percentile(delta[keep]/denom[keep],[2.5,97.5]).tolist() if keep.any() else None)
        result[name] = dict(n=len(ids),families=len(family),metrics=metrics,edits=pitch,
                            old_over=over(before),new_over=over(after))
    return result


def collect(paths,data,split,limit,device,retune):
    models = {}
    for path in paths:
        pair = {k:V2Codec(path,device,mode=k,retune_upper=retune and k=="auto") for k in ("auto","material")}
        label = pair["auto"].checkpoint
        if label in models or pair["material"].checkpoint!=label:
            raise ValueError("Repeated or changed checkpoint")
        models[label] = pair
    records = defaultdict(list)
    silence = []
    for i,(item,x) in enumerate(general.panel(data,split,limit),1):
        if not np.isfinite(x).all():
            raise ValueError("Invalid evaluation crop for "+item["source"])
        if not np.any(x):
            # Relative errors are undefined. Preserve these inputs as a
            # separate silence control, without replacing or redrawing them.
            peaks = {}
            for label,pair in models.items():
                codec = pair[item["mode"]]
                peaks[label] = float(abs(codec.decode(codec.encode(x))).max())
            silence.append(dict(**item,peaks=peaks))
            continue
        for label,pair in models.items():
            records[label].append(general.metrics(item,x,pair,None))
        if i%16==0:
            print(i,item["family"],flush=True)
    primary = next(iter(models))
    summaries = {}
    for label,pair in models.items():
        codec = pair["auto"]
        summaries[label] = dict(step=codec.step,recipe=codec.provenance["recipe"],corpus=codec.provenance["corpus"],
                                features=codec.provenance["features"],summary=general.aggregate(records[label]),
                                cases=records[label])
    return dict(base=primary,models=summaries,silence=silence,
                comparisons={k:compare(records[primary],v) for k,v in records.items() if k!=primary})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,nargs="+",required=True,help="Reference first")
    parser.add_argument("--split",choices=("valid","test"),default="valid")
    parser.add_argument("--max-per-family",type=int,default=32)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--retune-upper",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or
            a.max_per_family<1 or len(a.checkpoint)<2):
        parser.error("Use distinct checkpoints, positive counts, and a new output outside the corpus")
    torch.set_num_threads(2)
    info = collect(a.checkpoint,a.data,a.split,a.max_per_family,a.device,a.retune_upper)
    info.update(corpus=sha256(a.data/"corpus.json"),device=a.device,split=a.split,max_per_family=a.max_per_family,
                retune_upper=a.retune_upper,script=sha256(Path(__file__)),torch=str(torch.__version__),
                numpy=np.__version__,measurement=sha256(Path(general.__file__)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as stream:
        json.dump(info,stream,allow_nan=False,indent=2)
    for key,groups in info["comparisons"].items():
        for group,values in groups.items():
            sc = values["metrics"]["spectral_convergence"]
            print(key[:10],group,values["n"],"SC",round(sc["old"],4),round(sc["new"],4),
                  "paired",round(sc["paired_mean"],4),np.round(sc["bootstrap_95"],4))
