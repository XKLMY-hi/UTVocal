"""Complete independent songs: timing, breath placement and performed dynamics.

Only static training references are available to the generator. The scoring
clock and all held target frames are used after controls have been predicted.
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

from experiments import aligned_cache as cache,attack_alignment as alignment,fit_joint_timing as ft
from experiments import train_breath as breath,joint_panel as panel,joint_scores as songs
from utvocal import acoustic as am,analysis_v2 as ac,articulation as art,score_commands
from utvocal.joint import acoustics as ja,phrasing as ph,render,sequence as seq,tract
from utvocal.dsp import SR,HOP
from utvocal.provenance import sha256
from utvocal.svs import artifact,config,interpretation as ip,musicianship as mu
from utvocal.svs import score_data as sd,score_model


def timing_models(a,clock):
    reference = json.loads((a.timing/"validation.json").read_bytes())
    path = a.timing/"timing.json"
    code = reference["proof"]
    if (sha256(path)!=reference["sha256"] or code["alignment"]!=sha256(Path(alignment.__file__))
            or code["source"]!={k:sha256(a.data/k/"index.json") for k in ft.SOURCES}):
        raise ValueError("Wrong timing validation or score cache")
    zero = np.zeros_like(clock.weights)
    return dict(typical=art.Timing(zero,clock.medians),predicted=clock,paired=art.Timing.load(path))


def reader(a):
    doc = json.loads((a.breath/"report.json").read_bytes())
    model,proof = ph.Model.load(a.breath/"breath.json")
    if (doc["proof"]!=proof or proof!=breath.proof(a)
            or doc["model"]!=sha256(a.breath/"breath.json")):
        raise ValueError("Mismatched breathing data")
    return model


def references(data,voice,field):
    samples = []
    keys = set()
    for i,r in enumerate(cache.read(data/voice,voice,"train")):
        if r.split!="train" or r.source in keys:
            raise ValueError("Only disjoint training references")
        keys.add(r.source)
        phones = [(p.symbol,p.stop,None) for p in r.phones]
        samples.extend(sd.vowels(i,dict(phones=phones),r.frames))
    return sd.codebook(field,samples)[0],keys


def frontend(folder,device):
    meta,info,state = artifact.read_best(folder,"score")
    model = score_model.ScoreModel(config.Recipe.parse(meta["recipe"]).acoustic)
    model.load_state_dict(state["weights"],strict=True)
    field = tract.Field(state["curve"].numpy())
    clock = art.Timing(state["timing"].numpy(),state["medians"].numpy())
    return (model.eval().to(device),field,clock,state["table"].numpy(),dict(info,data=meta["data"]))


@torch.inference_mode()
def predict(items,clock,net,table,code,bank,performer,device,amounts):
    marks = clock.predict(items)
    lead = int((max(0,-int(marks[0,0]))+HOP-1)//HOP*HOP)
    samples = items[-1].end+SR//5
    grid = seq.proposed(items,marks,samples,lead=lead)
    c,p = performer.plan(am.units(items),samples,lead)
    plan = am.design(items,marks,samples,lead=lead,pitch=mu.motion(c,p,1.))
    db = np.where(c.active,(p[:,1]*6.).clip(-12.,12.),0.)
    base,color = ja.base(table,"guided",bank,grid.state,grid.midi)
    args = [torch.as_tensor(x,device=device)[None] for x in (grid.tokens,grid.features,grid.midi,code,color)]
    value = base+net.predict(*args)[0].cpu().numpy()*ja.SCALE
    result = {"template":am.controls(base,plan)}
    for amount in amounts:
        y = ip.dynamics(value,plan.on,db,amount)
        result[str(amount)] = render.apply(am.controls(y,plan),grid,bank,"mean100")
    return result,lead


def level(frames,windows):
    return np.asarray([np.mean(frames[a:b,ac.LEVEL],dtype=float)*mu.DB for _,a,b in windows])


def energy(pred,true):
    """Center per song to ignore arbitrary gain. Never discard predicted silence."""
    if pred.shape!=true.shape or len(pred)<2 or not np.isfinite(pred).all():
        raise ValueError("Missing vocal dynamics")
    ref = true-np.median(true)
    x = np.maximum(pred,-75.)
    est = x-np.median(x)
    jumps = abs(np.diff(ref))>=3.
    hits = np.sign(np.diff(est))==np.sign(np.diff(ref))
    corr = 0. if min(np.std(est),np.std(ref))<1.e-6 else float(np.corrcoef(est,ref)[0,1])
    spread = lambda v:float(np.percentile(v,90)-np.percentile(v,10))
    return dict(db=float(np.mean(abs(est-ref))),diff_db=float(np.mean(abs(np.diff(est)-np.diff(ref)))),
                correlation=corr,range_db=spread(est),true_db=spread(ref),
                range_error=abs(spread(est)-spread(ref)),correct=int((hits&jumps).sum()),
                pairs=int(jumps.sum()),quiet=int((pred < -45.).sum()),windows=len(pred))


def combine(rows):
    summed = ("correct","pairs","quiet","windows")
    return {k:(int(sum(row[k] for row in rows)) if k in summed else
               float(np.mean([row[k] for row in rows]))) for k in rows[0]}


def evaluate(a):
    torch.set_num_threads(2)
    records,coverage = alignment.read(a,a.split)
    if len(records)!={"valid":19,"test":21}[a.split]:
        raise ValueError("Incomplete independent songs")
    targets = {(sp,r.key):r for sp in ft.SOURCES for r in cache.read(a.data/sp,sp,a.split)}
    breaths = reader(a)
    respiratory = breath.evaluate(breath.examples(a,a.split),breaths)
    performer,selection = ip.selected(a.performance)
    performer = mu.Performer(performer,a.device)
    report = {}
    evidence = {}
    for folder in a.model:
        model,field,clock,table,meta = frontend(folder,a.device)
        if meta["data"]!=selection["data"]:
            raise ValueError("Performance and acoustic model sources differ")
        label = folder.name if folder.name!="score" else folder.parent.name
        if label in report:
            raise ValueError("Supply unique stage labels")
        clocks = timing_models(a,clock)
        timing = {k:ft.evaluate(records,v) for k,v in clocks.items()}
        projection = ja.Projection(field)
        if meta["data"] not in evidence:
            evidence[meta["data"]] = {sp:references(a.data,sp,field) for sp in ft.SOURCES}
        refs = evidence[meta["data"]]
        values = defaultdict(list)
        for r in records:
            code,keys = refs[r.singer]
            bank = projection.bank(code)
            estimates,lead = predict(r.items,clock,model,table,code,bank,performer,a.device,a.amounts)
            row = targets[r.singer,r.song]
            if row.source!=r.source or row.source in keys or row.split!=a.split:
                raise ValueError("Query and support crossed")
            windows = panel.windows(row)
            expected = level(row.frames,windows)
            for name,frames in estimates.items():
                x = songs.match(frames,lead,len(row.frames))
                values[r.singer,name].append(energy(level(x,windows),expected))
        speakers = {s:{k:combine(rows) for (v,k),rows in values.items() if v==s} for s in ft.SOURCES}
        mean = {k:combine([stats[k] for stats in speakers.values()]) for k in speakers["nit"]}
        report[label] = dict(info=meta,clock=timing,by_singer=speakers,balanced=mean)
        print(label,"timing ms",{k:round(v["all"]["mean"],2) for k,v in timing.items()})
        for name,s in mean.items():
            print(name,"level change corr range observed hits",*[round(s[k],3)
                  for k in ("db","diff_db","correlation","range_db","true_db","correct","pairs")])
    return dict(format="utvocal.svs.phrasing.v1",split=a.split,coverage=coverage,performance=selection,
                script=sha256(Path(__file__)),breath=respiratory,results=report,
                source={k:sha256(a.data/k/"index.json") for k in ft.SOURCES},
                timing=sha256(a.timing/"timing.json"),breathing=sha256(a.breath/"breath.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name,value in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs",
                           timing="outputs/initial/timing-B",breath="outputs/joint/breathA").items():
        p.add_argument("--"+name,type=Path,default=Path(value))
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--amounts",type=float,nargs="+",default=[0.,.5,1.])
    p.add_argument("--model",type=Path,action="append",required=True)
    p.add_argument("--performance",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or any(
            a.out.resolve().is_relative_to(q.resolve()) for q in
            (a.data,a.nit,a.pjs,a.timing,a.breath,a.performance,*a.model))):
        p.error("Use a new local report")
    score_commands.save_report(a.out,evaluate(a))
