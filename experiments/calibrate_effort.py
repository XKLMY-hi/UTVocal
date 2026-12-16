"""Validation-only calibration of shared effort before opening held singers.

The first comparison froze the three full-contrast representations. Re-use
those results unchanged, testing the attenuation levels from cross-fitting
on the same validation split. Leave every test singer out of both decisions.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch

from experiments import effort_wave as ew
from utvocal.provenance import sha256


ep,ef = ew.ep,ew.ef


def label(arm,gain):
    return arm if gain==1. else arm+"/"+str(gain)


def variant(model,choice):
    kind,_,s = choice.partition("/")
    scale = float(s or 1.)
    if kind not in ew.OPTIONS or scale not in ew.fit.STEPS or (kind=="base" and s):
        raise ValueError("Unrecognized effort setting")
    return kind,ef.Model(model.table*scale,model.proof)


def initial(a):
    doc = json.loads(a.first.read_text(encoding="utf8"))
    p = doc["proof"]
    if (doc["source"]["split"]!="valid" or doc["choice"]!=ew.choose(doc["reports"])
            or p["device"]!=a.device or p["model"]!=sha256(a.model)
            or p["script"]!=sha256(Path(ew.__file__)) or p["seed"]!=ew.SEED
            or any(sha256(getattr(a,k))!=v for k,v in p["decoder"].items())
            or any(p["code"][m.__name__]!=sha256(Path(m.__file__)) for m in
                   (ew.fit,ep,ef,ew.trial,ew.perf,ew.ac))):
        raise ValueError("Use the full-effort validation with the exact starting recipe")
    return doc


def run(a):
    start = time.perf_counter()
    prior = initial(a)
    model = ew.checked(a.model)
    proof = dict(first=sha256(a.first),script=sha256(Path(__file__)),model=sha256(a.model))
    if a.valid:
        valid = json.loads(a.valid.read_text(encoding="utf8"))
        if (valid["proof"]!=proof or valid["choice"]!=ew.choose(valid["reports"])
                or valid["source"]!=prior["source"] or valid["valid"] is not None):
            raise ValueError("Use a matching calibration result")
        choice = valid["choice"]
        names = list(dict.fromkeys(["base",choice["arm"],"shape","both"]))
        reports = {}
    else:
        names = ["base"]+[label(k,g) for k in ew.OPTIONS[1:] for g in ew.fit.STEPS if g<1.]
        reports = {"0":dict(prior["reports"]["0"])}
    pairs,info = ep.read(a.measurements,a.data,"test" if a.valid else "valid")
    if (not a.valid and prior["source"]!=info
            or any(info[k]!=model.proof["pairs"][k] for k in ("manifest","analysis"))):
        raise ValueError("Wrong calibration or measurement split")
    c = ew.Cases.from_pairs(pairs)
    lookup = ew.templates(c)
    raw = ep.controls(a.measurements,a.data,a.features,pairs)
    decoder = ew.trial.models(a)
    peaks = {}
    for shift in (ew.SHIFTS if a.valid else (0,)):
        block = reports.setdefault(str(shift),{})
        for name in names:
            arm,m = variant(model,name)
            observed,peak = ew.render(c,raw,m,decoder,arm,shift)
            if name=="base":
                reference = observed
            result = ew.summarize(c,ew.measures(c,observed,reference,lookup))
            if name in block and result!=block[name]:
                raise ValueError("Unmodified validation did not reproduce")
            block[name] = result
            peaks[f"{name}/{shift}"] = peak
            d = result["all"]
            print(shift,name,[round(d["means"].get(k,0),4) for k in ("target","band","alignment","person")],
                  d["counts"]["pitch"],d["counts"]["vowel"],round(time.perf_counter()-start,1),flush=True)
    return dict(proof=proof,reports=reports,source=info,choice=choice if a.valid else ew.choose(reports),
                valid=sha256(a.valid) if a.valid else None,peaks=peaks,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","data","measurements","features","checkpoint","code-model","upper-model","first","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--valid",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.features,a.data))):
        p.error("Save a fresh JSON outside the corpus")
    torch.set_num_threads(1)
    doc = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,allow_nan=False)
