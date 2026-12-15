"""Paired comparisons on the same validation recordings, with within-family uncertainty."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def identity(row):
    return row["source"], row["family"], row["style"], row["start"]


def matched(a, b):
    x,y = a["cases"], b["cases"]
    if (not x or len({r["source"] for r in x}) != len(x)
            or [identity(r) for r in x] != [identity(r) for r in y]):
        raise ValueError("Expected identical ordered clips from distinct recordings")
    for left,right in zip(x,y,strict=True):
        if "input_sha256" in left or "input_sha256" in right:
            if left.get("input_sha256") != right.get("input_sha256"):
                raise ValueError("Inputs changed")
        if not np.isclose(left["reference_rms"],right["reference_rms"],rtol=1e-6,atol=1e-9):
            raise ValueError("Different reference residuals")
        for key in left["systems"]["noise"]:
            if not np.isclose(left["systems"]["noise"][key],right["systems"]["noise"][key],
                              rtol=1e-5,atol=1e-6):
                raise ValueError("Shaped-noise control changed")


def describe(a,b,indices):
    """Paired mean (new minus old) and a 95% percentile interval, not a population claim."""
    diff = b-a
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite comparison")
    means = np.mean(diff[indices],axis=1)
    return dict(old=float(np.median(a)),new=float(np.median(b)),paired_mean=float(diff.mean()),
                bootstrap_95=np.percentile(means,[2.5,97.5]).tolist(),
                lower=int((diff<0).sum()),equal=int((diff==0).sum()),higher=int((diff>0).sum()))


def compare(a,b,arm="full",repeats=5000):
    matched(a,b)
    groups = defaultdict(list)
    for i,row in enumerate(a["cases"]):
        family = row["family"]
        groups[family].append(i)
        if family.startswith("vocalset/"):
            groups["vocalset"].append(i)
    result = {}
    for group in sorted(groups):
        ids = groups[group]
        # Hold each singer's contribution fixed. With two singers the interval
        # describes variation of clips in the panel, not variation between singers.
        strata = defaultdict(list)
        for i,k in enumerate(ids):
            strata[a["cases"][k]["family"]].append(i)
        rng = np.random.default_rng(4913)
        bootstrap = np.concatenate([rng.choice(values,size=(repeats,len(values)))
                                    for _,values in sorted(strata.items())],1)

        def vals(model,system,metric):
            return np.array([model["cases"][i]["systems"][system][metric] for i in ids])

        metrics = {k:describe(vals(a,arm,k),vals(b,"full",k),bootstrap) for k in
                   ("residual_sc","coherence","wave_sc","envelope_2ms","normalized_mae","log")}
        result[group] = dict(count=len(ids), families=len(strata), metrics=metrics,
                             old_peak_count=int((vals(a,arm,"peak")>1).sum()),
                             new_peak_count=int((vals(b,"full","peak")>1).sum()))
    return result


def read(paths):
    models = {}
    origin = None
    for path in paths:
        info = json.loads(path.read_text(encoding="utf8"))
        env = (info["device"],info["torch"],info["numpy"])
        if origin is not None and env != origin:
            raise ValueError("Use the same device, torch and numpy for comparisons")
        origin = env
        for key,item in info["models"].items():
            if key in models:
                raise ValueError("Duplicate model")
            models[key] = dict(item,corpus=info["corpus"],features=info["features"])
    return models,origin


def report(models,base):
    if base not in models:
        raise ValueError("Base model not found")
    out = {}
    ref = models[base]
    for key,r in models.items():
        if (ref["corpus"],ref["features"]) != (r["corpus"],r["features"]):
            if not all("input_sha256" in item for item in ref["cases"]+r["cases"]):
                raise ValueError("Cross-corpus pairing requires identical clip and control hashes")
        arms = {k:compare(r,r,k) for k in ("noise","muted","rolled")}
        if base != key:
            arms["base"] = compare(ref,r)
        out[key] = dict(config=r["config"],step=r["step"],corpus=r["corpus"],features=r["features"],
                        comparisons=arms)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,nargs="+")
    parser.add_argument("--base",help="Exact SHA-256 of a reference model. Defaults to first in input order.")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Expected a fresh report")
    models,env = read(args.input)
    base = args.base or next(iter(models))
    scores = report(models,base)
    for key,r in scores.items():
        if key == base:
            continue
        for group in ("vocalset","generated/glass","generated/tube"):
            value = r["comparisons"]["base"][group]["metrics"]["residual_sc"]
            print(key[:9],group, round(value["paired_mean"],5),
                  np.round(value["bootstrap_95"],5), value["lower"])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(dict(device=env[0],torch=env[1],numpy=env[2],base=base,repeats=5000,results=scores),stream,
                  indent=2,allow_nan=False)
