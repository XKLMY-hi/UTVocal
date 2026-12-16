"""Validation-only tradeoff between stochastic movement and vowel drift.

The first study optimized the distribution of individual changes. This
follow-up includes the cost of a single draw, particularly drift in vowel
centers. Reproduce the unmodified analysis before using the earlier arms.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import trajectory_score as ts, variation_score as vs
from utvocal.joint import short_variation as sv
from utvocal.provenance import sha256


WEIGHTS = dict(velocity=1.,vector_error=.2,step_error=.15,spread=.1,db=.5)
GAINS = (.5,1.,1.5,2.)


def summary(reports):
    result = {}
    for method in reports["nit"]:
        def vote(key):
            return float(np.mean([np.mean([s[key] for s in r[method]["songs"].values()])
                                  for r in reports.values()]))
        values = {k:vote(k) for k in reports["nit"][method]["mean"]}
        values["cost"] = sum(values[k]*v for k,v in WEIGHTS.items())
        result[method] = values
    return result


def select(reports):
    scores = summary(reports)
    def best(group):
        return min(group,key=lambda k:scores[k]["cost"])
    return dict(best=best(scores),white=best([k for k in scores if k.startswith("white/")]+["base"]),
                old=best([k for k in scores if k.startswith("trained/")]+["base"]))


def system(model,key):
    if key=="base":
        return model,0.
    method,amount = key.split("/")
    if float(amount) not in GAINS or method not in (*vs.METHODS,*sv.METHODS):
        raise ValueError("Unknown acoustic motion treatment")
    return sv.modes(model,method),float(amount)


def run(a):
    start = time.perf_counter()
    ts.verified(a)
    model = vs.verify_model(a.model,a.data)
    previous = json.loads(a.valid.read_text(encoding="utf8"))
    proof = dict(proof=previous["proof"],valid=sha256(a.valid),script=sha256(Path(__file__)),
                 shaping=sha256(Path(sv.__file__)),scores=sha256(Path(ts.__file__)),weights=WEIGHTS)
    if (proof["proof"]["device"]!=a.device or
            any(proof["proof"]["code"][m.__name__]!=sha256(Path(m.__file__))
                for m in (vs.trial,vs.fit_variation,vs.data,vs.jp,vs.sc,vs.var,vs.render,vs.tr,vs.perf,vs.ac))):
        raise ValueError("Restore the original baseline for this comparison")
    if a.calibration:
        fixed = json.loads(a.calibration.read_text(encoding="utf8"))
        if (fixed["proof"]!=proof or fixed["split"]!="valid" or fixed["decision"]!=select(fixed["reports"])):
            raise ValueError("Use matching validation reports")
        baseline = json.loads(a.test.read_text(encoding="utf8"))
        if (baseline["proof"]!=previous["proof"] or baseline["valid"]!=sha256(a.valid)
                or baseline["split"]!="test" or baseline["selection"]!=previous["selection"]):
            raise ValueError("Mismatched initial test results")
        methods = list(dict.fromkeys(["base",*fixed["decision"].values()]))
    else:
        methods = ["base"]+[f"{m}/{g}" for m in sv.METHODS for g in GAINS]
        baseline = previous
    split = baseline["split"]
    reports = baseline["reports"]
    voice = vs.render.Engine(a.joint_model,a.field,a.timing,a.tuner,correction="mean75",device=a.device)
    tuner = vs.Transitions.load(a.intonation,voice.proof["tuner"])
    decoder = vs.trial.models(a)
    rows,_ = vs.data.scores(a,split)
    banks = vs.data.banks(voice.prior.projection,a.data)["full"]
    for name in ("nit","pjs"):
        group = [s for s in rows if s.target.singer==name]
        songs = vs.setup(group,voice,tuner,banks[name])
        clips = vs.trial.gather([s.target for s in group])
        if not np.array_equal(np.concatenate([np.repeat(s.name,len(s.crops)) for s in songs]),clips.source):
            raise ValueError("Meter and score crop order differ")
        for key in methods:
            active,amount = system(model,key)
            waves = []
            for seed in vs.DRAWS:
                wave,pitch = vs.draw_wave(songs,active,amount,decoder,seed)
                waves.append(wave)
            r = vs.summarize(clips,waves,pitch)
            if key in reports[name]:
                original = reports[name][key]
                if (any(original[k]!=r[k] for k in ("n","correct","within","missing"))
                        or any(abs(original["mean"][k]-v)>1.e-5 for k,v in r["mean"].items())):
                    raise ValueError("The baseline did not reproduce")
            reports[name][key] = r
            print(name,key,[round(r["mean"][k],4) for k in ("velocity","motion","step_error","db","spread")],
                  round(time.perf_counter()-start,1),flush=True)
    return dict(proof=proof,reports=reports,summary=summary(reports),split=split,seconds=time.perf_counter()-start,
                decision=fixed["decision"] if a.calibration else select(reports),
                calibration=sha256(a.calibration) if a.calibration else None,test=sha256(a.test) if a.test else None)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","data","nit","pjs","timing","tuner","intonation","joint-model","field",
              "checkpoint","code-model","upper-model","valid","out"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("calibration","test"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (bool(a.calibration)!=bool(a.test) or a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.data,a.nit,a.pjs))):
        p.error("Use a new JSON outside the data. Pair --test with --calibration")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
    print(result["decision"])
