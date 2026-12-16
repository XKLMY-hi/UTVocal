"""Can sustained portions of other CV rows replace standalone Japanese vowels?

Withhold whole rows, including all five candidate waveforms, before estimation.
Never use a held consonant's spectrum, F0 or landmarks to prepare the score.
"""
import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import carrier_split as split, joint_bank as jb
from utvocal import bank_timbre as bt
from utvocal.joint import energy, scaling, profile, tract as tr
from utvocal.provenance import sha256
from utvocal.timbre import centered


PANELS = tuple(jb.bt.GROUPS)
METHODS = ("single","syllables","both","balanced")


def partitions(layer,exclude,hidden=None):
    """Return isolated references, CV references, held rows. Empty fold is for independent songs."""
    if exclude is not None and exclude not in PANELS:
        raise ValueError("Unknown holdout")
    if hidden is not None and hidden not in tuple(tr.VOWELS):
        raise ValueError("Invalid masked vowel")
    hold = tuple(k for k in jb.ROLES if exclude and k in jb.bt.GROUPS[exclude])
    omit = {r.source for (k,v),r in layer.targets.items() if k in hold or v==hidden}
    direct = tuple(r for r in layer.references if r.vowel!=hidden)
    other = tuple(r for (k,v),r in layer.targets.items() if k not in hold and v!=hidden)
    ids = {r.source for r in direct+other}
    n = tr.K-int(hidden is not None)
    if (len(direct)!=n or len(other)!=n*(len(jb.ROLES)-len(hold))
            or len(ids)!=len(direct)+len(other) or ids & omit
            or any(r.vowel==hidden for r in direct+other)
            or any(r.vowel!=v for (k,v),r in layer.targets.items())):
        raise ValueError("Overlapping, missing or mislabeled support")
    return direct,other,hold


def choices(estimator,fingerprint,direct,other):
    """Equal-weight alternative averages two fitted codes. No artificial waveforms or fake F0."""
    out = {}
    for k,refs in (("single",direct),("syllables",other),("both",direct+other)):
        out[k],_ = estimator.choose(refs,fingerprint)
    a,b,c = (out[k] for k in METHODS[:3])
    if tuple(bool(i) for i in a.coverage)!=tuple(bool(i) for i in b.coverage):
        raise ValueError("Compare equal vowel inventories")
    out["balanced"] = profile.Profile(fingerprint,c.coverage,(a.code+b.code)*.5)
    return out


def panel(layer,fold,hidden,voice,estimator):
    a,b,held = partitions(layer,fold,hidden)
    out = choices(estimator,voice.proof["field"],a,b)
    if hidden and any(p.coverage[tr.VOWELS.index(hidden)] for p in out.values()):
        raise ValueError("Query evidence reached the prior")
    return held,out


def diagnostic(pred,ctx,models,shift):
    if models is None:
        return jb.controls(pred,ctx)
    codec,texture,upper = models
    return jb.response(codec,jb.edit(pred,shift),ctx,texture,upper)


def run_layer(voice,estimator,models,layer,shifts):
    if models is None and tuple(shifts)!=(0,):
        raise ValueError("An F0 edit does not change the other controls")
    bank = {(fold,missing):panel(layer,fold,missing,voice,estimator)
            for fold in PANELS for missing in (None,*tr.VOWELS)}
    records = []
    for vowel in tr.VOWELS:
        s = jb.request(layer.midi,vowel)
        plan,ctx = voice.preview(s),jb.window(s)
        for hidden in (None,vowel):
            anchor = None
            same = {}
            for fold in PANELS:
                roles,arms = bank[fold,hidden]
                indices = [i for i,r in enumerate(jb.ROLES) if r in roles]
                rows = {i:dict(layer=layer.key,vowel=vowel,fold=fold,role=tuple(jb.ROLES)[i],
                               available=hidden is None,scores={}) for i in indices}
                for label,prof in arms.items():
                    if label=="single" and same:
                        if not np.array_equal(same["code"],prof.code):
                            raise ValueError("Changed isolated reference")
                        by_shift = same["scores"]
                    else:
                        engine = copy(voice)
                        engine.bank = prof.bank(engine)
                        pred = engine.prepare(s,plan)
                        if anchor is not None and not np.array_equal(anchor,pred.plan.pitch):
                            raise ValueError("Changing bank altered F0")
                        anchor = pred.plan.pitch
                        by_shift = {shift:jb.judge(diagnostic(pred,ctx,models,shift),layer,{},vowel)
                                    for shift in shifts}
                        if label=="single":
                            same.update(code=prof.code,scores=by_shift)
                    for shift,values in by_shift.items():
                        for i in indices:
                            rows[i]["scores"][label+"/"+str(shift)] = values[i]
                records.extend(rows.values())
    return records


def summary(rows):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        key = r["layer"],r["vowel"],r["role"],r["available"]
        if key in seen:
            raise ValueError("Repeated vowel target")
        seen.add(key)
        layer = r["layer"]
        group = "ordinary" if layer in jb.ORDINARY else "CV" if layer=="CV" else "style"
        for tag in ("all",group,"layer/"+layer,"vowel/"+r["vowel"],"held/"+r["fold"]):
            groups[("full/" if r["available"] else "missing/")+tag].append(r["scores"])
    result = {}
    for tag,collection in groups.items():
        result[tag] = {}
        for key in collection[0]:
            values = [r[key] for r in collection]
            common = "single/"+key.split("/")[1]
            result[tag][key] = dict(**jb.report(values),closer=sum(r[key]["db"]<r[common]["db"] for r in collection))
    return result


def run(a):
    start = time.perf_counter()
    voice,estimator,codec,texture,upper = split.prepare(a)
    energy.configure(codec,"limit")
    groups = jb.collect(a.tyc,a.cv)
    check = None
    inputs = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    if a.previous:
        old = json.loads(a.previous.read_text(encoding="utf8"))
        if (old["script"]!=sha256(Path(__file__)) or old["audio"]
                or any(inputs[k]!=v for k,v in old["inputs"].items())):
            raise ValueError("Different control study")
        check = old["cases"]
        if not a.audio:
            raise ValueError("Provide --audio to follow up the control study")
    records = []
    for layer in groups.values():
        local = run_layer(voice,estimator,None,layer,(0,))
        if check is not None:
            for expected,r in zip(check[len(records):len(records)+len(local)],local,strict=True):
                for k,v in r.items():
                    if k!="scores" and v!=expected[k]:
                        raise ValueError("Changed row ordering")
                for k,v in r["scores"].items():
                    old = expected["scores"][k]
                    if v["prediction"]!=old["prediction"] or abs(v["db"]-old["db"])>.0005:
                        raise ValueError("Changed baseline prediction")
        if a.audio:
            local = run_layer(voice,estimator,(codec,texture,upper),layer,jb.SHIFTS)
        records.extend(local)
        print(layer.key,len(records),round(time.perf_counter()-start,1),flush=True)
    if len(records)!=990 or (check and len(check)!=len(records)):
        raise ValueError("Incomplete vowel panel")
    return dict(inputs=inputs,script=sha256(Path(__file__)),device=a.device,audio=a.audio,
                code={m.__name__:sha256(Path(m.__file__)) for m in (split,jb,bt,scaling,profile,energy,tr)},
                summary=summary(records),cases=records,seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tyc","cv","timing","tuner","field","joint-model","checkpoint","code-model",
                 "upper-model","atlas","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--previous",type=Path)
    p.add_argument("--audio",action="store_true")
    a = p.parse_args()
    if a.audio!=bool(a.previous):
        p.error("Pass both --audio and --previous for the waveform study")
    split.save(a,run,p)
