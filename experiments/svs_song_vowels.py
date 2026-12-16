"""Does an independently predicted performance preserve sung Japanese vowels?

The singer code comes only from training recordings of that singer. The
written score drives everything else, including the proposed F0. The query
phones and waveforms are scoring targets only. The identity gallery excludes
all windows from the query song, and predicted silence counts against recall.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


import numpy as np
import torch

from experiments import aligned_cache as cache,joint_panel as panel,joint_scores as songs
from experiments import svs_ablation_panel as trial,svs_phrasing as phr,svs_score_audio as benchmark
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.joint import tract
from utvocal.joint.profile import Profile
from utvocal.provenance import sha256
from utvocal.svs import artifact,balance,interpretation as ip,musicianship as mu,runtime
from utvocal.svs import score_data as sd


def reference(data,singer,engine):
    samples,keys = [],set()
    for i,row in enumerate(cache.read(data/singer,singer,"train")):
        if row.split!="train" or row.singer!=singer or row.source in keys:
            raise ValueError("Invalid training support")
        keys.add(row.source)
        phones = [(p.symbol,p.stop,None) for p in row.phones]
        samples.extend(sd.vowels(i,dict(phones=phones),row.frames))
    coverage = tuple(int(x) for x in np.bincount([r[0] for r in sd.pooled(samples)],minlength=tract.K))
    if min(coverage)<1:
        raise ValueError("Missing vowel support")
    code = sd.codebook(engine.projection.field,samples)[0]
    return Profile(engine.proof["field"],coverage,code),keys


def load(a):
    if a.model:
        engine = runtime.Engine(a.model,device=a.device)
        meta = dict(model=sha256(a.model/artifact.MANIFEST))
    else:
        if a.split!="valid":
            raise ValueError("Ablations use only the validation partition")
        engine = trial.Trial(a.score,a.device)
        engine.wave,probe = trial.load_probe(a.probe,a.device)
        model,choice = ip.selected(a.performance)
        if choice["data"]!=engine.info["data"]:
            raise ValueError("Different source partitions")
        engine.performance = ip.Interpretation(mu.Performer(model,engine.device),engine.tuner,ip.Amounts())
        meta = dict(score=engine.info,performance=choice,wave=probe)
    return engine,meta


def report(group,values):
    measures = group.measure(group.extract(values))
    energy = [phr.energy(phr.level(values[row.key],group.windows[row.key]),
                         phr.level(row.frames,group.windows[row.key])) for row in group.rows]
    x = measures["all"]
    m = np.asarray(x["matrix"])
    if not m.sum(1).all():
        raise ValueError("No instances of one or more vowels")
    measures["energy"] = phr.combine(energy)
    measures["balanced_recall"] = float(np.mean(m.diagonal()/m.sum(1)))
    print("vowels",x["correct"],x["total"],m.diagonal().tolist(),"macro",round(measures["balanced_recall"],4),
          "envelope",round(measures["window_db"],4),"corr",round(measures["energy"]["correlation"],4),flush=True)
    return measures


def evaluate(a):
    torch.set_num_threads(2)
    start = time.perf_counter()
    engine,meta = load(a)
    result = {}
    for name in ("nit","pjs"):
        support,sources = reference(a.data,name,engine)
        scores,_ = getattr(songs,name+"_inputs")(getattr(a,name),a.split)
        targets = [r for r in cache.read(a.data/name,name,a.split) if r.key in scores]
        if ({r.key for r in targets}!=set(scores) or len(targets)!=len(scores)
                or sources & {r.source for r in targets}):
            raise ValueError("Query and support overlap")
        engine.set_profile(support)
        gallery = panel.Panel(targets)
        outputs = defaultdict(dict)
        durations = defaultdict(list)
        for r in targets:
            sheet = benchmark.sheet(scores[r.key])
            pred = engine.prepare(sheet)
            if pred.plan.lead:
                raise ValueError("Independent score clock expected")
            n = len(r.frames)
            outputs["control"][r.key] = songs.match(pred.controls,0,n)
            for mode in a.balance:
                tic = time.perf_counter()
                if mode=="model":
                    x = engine.synthesize(pred)
                else:
                    if getattr(engine,"balance","none")!="none":
                        raise ValueError("Avoid applying the same correction twice")
                    x = engine.synthesize(replace(pred,controls=balance.match(pred.controls,mode)))
                if x.shape!=(sheet.samples,) or not np.isfinite(x).all():
                    raise ValueError("Incomplete rendering")
                durations[mode].append(time.perf_counter()-tic)
                p = ac.analyze(np.pad(x,(0,-len(x)%(4*HOP))),version=ac.REFINED)
                outputs[mode][r.key] = songs.match(p,0,n)
            print(name,r.key,round(time.perf_counter()-start,2),flush=True)
        measured = {}
        for mode,values in outputs.items():
            print(name,mode,end=" ")
            measured[mode] = report(gallery,values)
        result[name] = dict(songs=len(targets),training_sources=len(sources),coverage=support.coverage,
                            seconds={k:sum(v) for k,v in durations.items()},estimates=measured)
    if sum(v["songs"] for v in result.values())!={"valid":19,"test":21}[a.split]:
        raise ValueError("Missing independent songs")
    return dict(format="utvocal.svs.song_vowels.v1",selection=meta,split=a.split,shared_performed_pitch=False,
                script=sha256(Path(__file__)),balance=sha256(Path(balance.__file__)),
                source={k:sha256(a.data/k/"index.json") for k in result},results=result,
                seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,path in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs").items():
        p.add_argument("--"+k,type=Path,default=Path(path))
    for k in ("model","score","probe","performance"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--balance",choices=(*balance.MODES,"model"),nargs="+",default=["model"])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    files = (a.score,a.probe,a.performance)
    if ((a.model and any(files)) or (not a.model and not all(files))
            or a.out.exists() or a.out.suffix.lower()!=".json"
            or len(set(a.balance))!=len(a.balance)
            or a.split=="test" and (not a.model or a.balance!=["model"])
            or any(a.out.resolve().is_relative_to(f.resolve()) for f in
                   (a.data,a.nit,a.pjs,a.model,*files) if f)):
        p.error("Provide an exported model or complete trial, and a new local report")
    score_commands.save_report(a.out,evaluate(a))
