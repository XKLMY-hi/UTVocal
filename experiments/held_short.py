"""Test short-window motion choices without selecting on the external songs.

Same held singer/score panel, sparse support, four paired draws and analysis
as held_variation. Reproduce a full baseline song per singer and reuse the
original all-song controls. No fitting, audio export or saved embeddings.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch

from experiments import held_variation as hv, short_variation as trial
from utvocal.provenance import sha256


def selections(a):
    args = argparse.Namespace(**{k:v for k,v in vars(a).items() if k not in ("history","calibration")})
    previous,stamp = hv.panel(args)
    old = hv.ts.verified(args)
    baseline = json.loads(a.history.read_text(encoding="utf8"))
    if (baseline["proof"]!=stamp or baseline["smoke"] or len(baseline["cases"])!=len(previous)
            or set(baseline["summary"])!=set(old)):
        raise ValueError("Need a complete baseline on the identical held songs")
    valid = json.loads(a.valid.read_text(encoding="utf8"))
    fixed = json.loads(a.calibration.read_text(encoding="utf8"))
    decision = fixed["decision"]
    proof = dict(proof=valid["proof"],valid=sha256(a.valid),script=sha256(Path(trial.__file__)),
                 shaping=sha256(Path(trial.sv.__file__)),scores=sha256(Path(hv.ts.__file__)),weights=trial.WEIGHTS)
    if (fixed["split"]!="valid" or fixed["proof"]!=proof or fixed["calibration"] or fixed["test"]
            or decision!=trial.select(fixed["reports"]) or valid["proof"]["device"]!=a.device):
        raise ValueError("Use the unchanged validation decision")
    model = old["base"][0]
    systems = {key:trial.system(model,key) for key in decision.values() if key not in old}
    meta = dict(history=sha256(a.history),calibration=sha256(a.calibration),script=sha256(Path(__file__)),
                baseline=stamp,decision=decision,weights=trial.WEIGHTS)
    return previous,baseline["cases"],old,systems,meta


def check(reference,case):
    if (case["singer"],case["key"],case["windows"])!=(reference["singer"],reference["key"],reference["windows"]):
        raise ValueError("The song, singer, window set or drawing order changed")


def reproduce(reference,current):
    if (len(current["draws"])!=len(hv.SEEDS) or set(current["scores"])!=set(reference["scores"])
            or any(abs(x-reference["scores"][k])>1.e-5 for k,x in current["scores"].items())
            or any(a[k]!=b[k] for a,b in zip(current["draws"],reference["draws"],strict=True)
                   for k in ("pitch","labels"))):
        raise ValueError("A previous full song did not reproduce")


def combine(previous,case,old,extra,repeat):
    check(previous,case)
    want = set(extra)|({"base"} if repeat else set())
    if set(previous["results"])!=set(old) or set(case["results"])!=want or set(extra)&set(old):
        raise ValueError("Changed treatment or controls")
    if repeat:
        reproduce(previous["results"]["base"],case["results"]["base"])
    results = {**previous["results"],**{k:case["results"][k] for k in extra}}
    scores = {}
    for key,result in results.items():
        row = result["scores"]
        cost = sum(scale*row[k] for k,scale in trial.WEIGHTS.items())
        scores[key] = dict(result,scores=dict(row,cost=cost))
    return dict(case,results=scores)


def run(a):
    start = time.perf_counter()
    prior,history,old,systems,proof = selections(a)
    engines = hv.models(a)
    voice = engines[0]
    projection = voice.prior.projection
    jh = hv.jh
    data = {r.key:r for r in jh.kd.kd.read(a.held)}
    seen = Counter()
    groups,_ = jh.groups({k:jh.kd.observe(row,seen) for k,row in data.items()})
    cache = a.out.with_suffix(".parts")
    cache.mkdir(parents=True,exist_ok=True)
    out,replayed = [],set()
    for i,group in enumerate(groups):
        group.check()
        bank = projection.bank(projection.field.prepare(group.sparse))
        songs = {k:jh.Query.make(data[k],voice.timing,voice.tuner) for k in group.targets}
        tables = jh.test_windows(songs)
        for k,song in songs.items():
            n = len(out)
            first = group.singer not in replayed
            path = cache/f"{n:03d}.json"
            check(history[n],dict(singer=group.singer,key=k,windows=len(tables[k]["v"])))
            if path.exists():
                record = json.loads(path.read_text(encoding="utf8"))
                if record["proof"]!=proof or record["offset"]!=n:
                    raise ValueError("Stale comparison")
                case = record["case"]
            else:
                t0 = time.perf_counter()
                render = {"base":old["base"]} if first else {}
                render.update(systems)
                case = hv.evaluate(song,tables[k],bank,engines,render,prior[k],n)
                case["seconds"] = time.perf_counter()-t0
            merged = combine(history[n],case,old,systems,first)
            if not path.exists():
                with path.open("x",encoding="utf8") as f:
                    json.dump(dict(offset=n,proof=proof,case=case),f,allow_nan=False)
            replayed.add(group.singer)
            out.append(merged)
        print(i+1,len(out),round(time.perf_counter()-start,1),flush=True)
    if (len(out)!=101 or {r["key"] for r in out}!=set(prior) or len(replayed)!=21
            or sum(r["windows"] for r in out)!=9574):
        raise ValueError("Incomplete paired evaluation")
    return dict(proof=proof,credit=jh.kd.kd.CREDIT,cases=out,summary=hv.summarize(out,[*old,*systems]),
                seconds=time.perf_counter()-start,evaluation_seconds=sum(r["seconds"] for r in out),
                baseline_checks=len(replayed))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("joint-model","field","timing","tuner","intonation","checkpoint","code-model","upper-model",
              "held","clock","model","data","valid","history","calibration","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.held,a.data))):
        p.error("Use a new JSON outside the training and evaluation data")
    torch.set_num_threads(1)
    result = run(a)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False)
