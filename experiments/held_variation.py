"""Full-waveform stochastic motion test on the frozen Kodoku evaluation split.

Research-only. No optimization or exported singer features. The first draw
repeats the exact deterministic PCM baseline from the timing comparison.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import held_clock as hc, trajectory_score as ts, variation_score as vs
from utvocal import code_texture
from utvocal.joint import render, energy
from utvocal.joint.options import Transitions
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


base,pa,jh = hc.base,hc.pa,hc.jh
SEEDS = (421,*vs.DRAWS[1:])


def models(a):
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,correction="mean75",device=a.device)
    tuner = Transitions.load(a.intonation,voice.proof["tuner"])
    codec = V2Codec(a.checkpoint,a.device)
    texture = code_texture.load(codec,"flow8",a.code_model)
    upper = code_texture.Upper.load(codec,a.upper_model)
    previous = codec.model.carrier
    energy.configure(codec,"limit")
    carrier = {"limit":codec.model.carrier}
    codec.model.carrier = previous
    return voice,tuner,(codec,texture,upper,carrier)


def verify_baseline(old,pitch,labels,db):
    if (pitch!=old["pitch"] or labels!=old["labels"] or abs(db-old["scores"]["window_db"])>.0005):
        raise ValueError("Pre-registered PCM baseline did not reproduce")


def evaluate(song,tab,bank,engines,systems,previous,offset):
    voice,tuner,decoder = engines
    items = tuple(x for e in song.row.events if (x:=jh.kd.general.item(e)) is not None)
    plan,script,spans,nuclei = jh.sc.design(items,voice.timing,tuner)
    pred = base.upstream(plan,script,spans,nuclei,voice,bank)
    n = len(song.frames)
    rows,local = pa.indices(tab["windows"],n)
    real = song.frames[rows]
    motion = pa.motion(real,local)
    results = {}
    for name,(model,gain) in systems.items():
        estimates,details = [],[]
        for seed in SEEDS:
            current = ts.locked(pred,script,model,gain,seed+1009*offset)
            samples,_ = pa.audio(current,*decoder,seed=seed)
            wave = samples["limit"]
            aligned = pa.align(wave,current,n)
            x = pa.analyze(aligned,rows)
            desc,_ = base.analysis(tab,x,local,motion)
            pitch = pa.evidence(aligned,tab["windows"],current)
            if name=="base" and seed==421:
                verify_baseline(previous["results"]["new"],pitch,desc["labels"],desc["scores"]["window_db"])
            estimates.append(x)
            labels = desc["labels"]
            details.append(dict(peak=float(abs(wave).max()),pitch=pitch,
                                labels={k:labels[k] for k in ("total","correct","rejected","matrix")}))
        scores = ts.mean(ts.cells(np.stack(estimates),real,local))
        scores["pitch"] = float(np.mean([d["pitch"]["correct"]/len(local) for d in details]))
        if details[0]["labels"]["total"]:
            scores["hit"] = float(np.mean([d["labels"]["correct"]/len(local) for d in details]))
        results[name] = dict(draws=details,scores=scores)
    return dict(singer=previous["singer"],key=song.row.key,windows=len(local),results=results)


def clustered(rows,arm,metric):
    values = defaultdict(list)
    for row in rows:
        data = row["results"][arm]["scores"]
        if metric in data:
            values[row["singer"]].append(data[metric])
    return {k:float(np.mean(v)) for k,v in values.items()}


def summarize(rows,arms):
    # Preserve every singer's bundle of songs and draws in each paired resample.
    summary = {}
    for arm in arms:
        scores = {}
        for key in sorted(set().union(*(r["results"][arm]["scores"] for r in rows))):
            values = clustered(rows,arm,key)
            people = sorted(values)
            rng = np.random.default_rng(104)
            bootstrap = rng.integers(len(people),size=(10000,len(people)))
            delta = {}
            for other in arms:
                if arm==other:
                    continue
                ref = clustered(rows,other,key)
                if set(ref)!=set(people):
                    raise ValueError("Mismatched people")
                d = np.array([values[k]-ref[k] for k in people])
                delta[other] = dict(mean=float(d.mean()),lower=int((d<0).sum()),
                                    ci=np.quantile(d[bootstrap].mean(1),[.025,.975]).tolist())
            scores[key] = dict(mean=float(np.mean(list(values.values()))),people=len(people),delta=delta)
        draws = []
        for i,seed in enumerate(SEEDS):
            group = [r["results"][arm]["draws"][i] for r in rows]
            counts = {key:{k:int(sum(d[key][k] for d in group)) for k in group[0][key] if k!="matrix"}
                      for key in ("labels","pitch")}
            matrix = np.sum([d["labels"]["matrix"] for d in group],axis=0)
            draws.append(dict(seed=seed,peak=max(d["peak"] for d in group),matrix=matrix.tolist(),**counts))
        summary[arm] = dict(scores=scores,draws=draws)
    return summary


def panel(a):
    inputs = {k:sha256(p) for k,p in vars(a).items() if isinstance(p,Path) and p.is_file()}
    prev = json.loads(a.clock.read_text(encoding="utf8"))
    proof = prev["proof"]
    panel_hash = sha256(a.held/"index.json")
    aliases = dict(joint_model="updated",timing="updated_timing")
    if (prev["script"]!=sha256(Path(hc.__file__)) or proof["script"]!=sha256(Path(base.__file__))
            or prev["device"]!=a.device or panel_hash!=proof["panel"]
            or any(proof["inputs"][aliases.get(k,k)]!=v for k,v in inputs.items() if k not in {"clock","model","valid"})
            or any(proof["code"][m.__name__]!=sha256(Path(m.__file__)) for m in (pa,jh,jh.sc,jh.jp,jh.kd))):
        raise ValueError("Use the original timing models and held waveform benchmark")
    history = {r["key"]:r for r in prev["cases"]}
    if len(history)!=101 or len(prev["cases"])!=101:
        raise ValueError("Incomplete timing benchmark")
    meta = dict(inputs=inputs,panel=panel_hash,device=a.device,script=sha256(Path(__file__)),seeds=list(SEEDS),
                code={m.__name__:sha256(Path(m.__file__)) for m in (ts,vs,vs.var,pa,base,jh,render,energy,code_texture)})
    return history,meta


def run(a):
    start = time.perf_counter()
    prior,proof = panel(a)
    systems = ts.verified(a)
    engines = models(a)
    voice = engines[0]
    projection = voice.prior.projection
    data = {r.key:r for r in jh.kd.kd.read(a.held)}
    seen = Counter()
    groups,_ = jh.groups({k:jh.kd.observe(row,seen) for k,row in data.items()})
    cache = a.out.with_suffix(".parts")
    cache.mkdir(parents=True,exist_ok=True)
    out = []
    for i,group in enumerate(groups):
        group.check()
        bank = projection.bank(projection.field.prepare(group.sparse))
        songs = {k:jh.Query.make(data[k],voice.timing,voice.tuner) for k in group.targets}
        tables = jh.test_windows(songs)
        for k,s in songs.items():
            path = cache/f"{len(out):03d}.json"
            if prior[k]["singer"]!=group.singer or len(tables[k]["v"])!=prior[k]["windows"]:
                raise ValueError("Unexpected singer or test window count")
            if path.exists():
                doc = json.loads(path.read_text(encoding="utf8"))
                case = doc["case"]
                if (doc["proof"]!=proof or case["key"]!=k or case["singer"]!=group.singer
                        or set(case["results"])!=set(systems) or case["windows"]!=prior[k]["windows"]):
                    raise ValueError("Stale or mismatched partial evaluation")
            else:
                t0 = time.perf_counter()
                case = evaluate(s,tables[k],bank,engines,systems,prior[k],len(out))
                case["seconds"] = time.perf_counter()-t0
                with path.open("x",encoding="utf8") as f:
                    json.dump(dict(proof=proof,case=case),f,allow_nan=False)
            out.append(case)
        print(i+1,len(out),round(time.perf_counter()-start,1),flush=True)
        if a.smoke:
            break
    if not a.smoke and (len(out)!=101 or {r["key"] for r in out}!=set(prior)
                        or len({r["singer"] for r in out})!=21 or sum(r["windows"] for r in out)!=9574):
        raise ValueError("Incomplete held set")
    return dict(proof=proof,credit=jh.kd.kd.CREDIT,cases=out,summary=summarize(out,systems),smoke=a.smoke,
                seconds=time.perf_counter()-start,evaluation_seconds=sum(r["seconds"] for r in out))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("joint-model","field","timing","tuner","intonation","checkpoint","code-model","upper-model",
              "held","clock","model","data","valid","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.held,a.data))):
        p.error("Use a new report outside the training and evaluation data")
    torch.set_num_threads(1)
    result = run(a)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False)
