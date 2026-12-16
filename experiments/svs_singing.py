"""Song-level performance tests. Predict a complete curve without reference F0.

The input clock comes from the score. Only the scoring code can access the
two independent F0 tracks. Count whole songs, then singers, as units.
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

from experiments import joint_pitch as jp
from utvocal import score,score_commands
from utvocal.dsp import HOP,SR
from utvocal.provenance import sha256
from utvocal.svs import artifact,config,runtime,score_model
from utvocal.svs import musicianship as mu,interpretation as ip


def pitch_stage(folder,device):
    if (folder/artifact.MANIFEST).is_file():
        pair = artifact.read(folder)
        model = pair.frontend.pitch
        meta = pair.metadata
        info = meta["selection"]["score"]
    else:
        meta,info,state = artifact.read_best(folder,"score")
        net = score_model.ScoreModel(config.Recipe.parse(meta["recipe"]).acoustic)
        net.load_state_dict(state["weights"],strict=True)
        model = net.pitch
    if meta["recipe"]["name"]!="pretrain":
        raise ValueError("Use a real pretraining checkpoint")
    return runtime.RelativePitch(model.eval().to(device),torch.device(device)),dict(
        **info,source=meta["source"],data=meta["data"])


def regions(s):
    starts,ends,midi = np.array([(u.note.start,u.note.end,u.note.midi) for u in s.units]).T
    t = (s.rows+1)*HOP
    k = np.searchsorted(starts,t,side="right")-1
    if (k<0).any() or (t>=ends[k]).any():
        raise ValueError("Target outside the annotated note")
    early = t-starts[k]<.08*SR
    late = ends[k]-t<=.08*SR
    connected = np.r_[False,starts[1:]==ends[:-1]]
    leap = connected & (np.r_[0,abs(np.diff(midi))]>=3)
    # A connected transition can start on the preceding note.
    def around(event):
        return (early & event[k]) | (late & np.r_[event[1:],False][k])
    masks = dict(all=np.ones(len(t),bool),edge=s.edge,interior=~s.edge,
                 onset=early & ~connected[k],release=late & ~np.r_[connected[1:],False][k],
                 legato=around(connected),leap=around(leap))
    return masks,t,k,starts,ends


def sustained(s,curve):
    """Within-note change over 80 ms, comparing magnitudes without phase alignment."""
    _,t,k,start,end = regions(s)
    next_t = t+round(.08*SR)
    j = np.minimum(np.searchsorted(t,next_t),len(t)-1)
    use = ((t[j]==next_t) & (k==k[j]) & (end[k]-start[k]>=.50*SR)
           & (t-start[k]>=.15*SR) & (end[k]-next_t>=.09*SR))
    if not use.any():
        return None
    def level(y):
        return float(np.median(abs(y[j[use]]-y[use])))
    true = level(s.target)
    pred = level(s.measure(curve))
    return dict(pairs=int(use.sum()),notes=len(np.unique(k[use])),observed=true,pred=pred,
                gap=abs(true-pred))


def assess(s,curve):
    if curve.shape!=s.a.shape or not np.isfinite(curve).all():
        raise ValueError("Incomplete curve")
    err = abs(s.measure(curve)-s.target)
    parts = {}
    for name,m in regions(s)[0].items():
        if not m.any():
            continue
        x = err[m]
        # Keep the untrimmed error and tails. Capping at two semitones is an
        # additional robustness measure, never an inferred key correction.
        parts[name] = dict(n=len(x),mae=float(x.mean()),capped=float(x.clip(max=200.).mean()),
                           hit=int((x<=50.).sum()),large=int((x>200.).sum()))
    steps = abs(np.diff(curve)[s.active[:-1]&s.active[1:]])
    return dict(parts=parts,held=sustained(s,curve),
                jumps=int((steps>100.).sum()),maximum=float(steps.max(initial=0.)))


def macro(rows):
    keys = sorted({k for r in rows for k in r["parts"]})
    summary = {}
    for k in keys:
        items = [r["parts"][k] for r in rows if k in r["parts"]]
        summary[k] = dict(units=len(items),**{n:sum(r[n] for r in items) for n in ("n","hit","large")},
                          **{n:float(np.mean([r[n] for r in items])) for n in ("mae","capped")})
    held = [r["held"] for r in rows if r["held"]]
    h = dict(units=len(held),**{k:sum(r[k] for r in held) for k in ("pairs","notes")},
             **{k:float(np.mean([r[k] for r in held])) for k in ("observed","pred","gap")}) if held else None
    return dict(parts=summary,held=h,jumps=sum(r["jumps"] for r in rows),
                maximum=max(r["maximum"] for r in rows))


def songs(a):
    if a.split=="external":
        from experiments import kodoku_refs as kd
        # Never persist an external singer's curve, profile, key or lyrics.
        for r in kd.kd.read(a.held):
            cat = np.asarray([kd.general.category(e) for e in r.events])
            yield r.key.split("__")[0],jp.tp.song(r.key,kd.general.grid(r.events),r.f0,r.score_samples+HOP,cat)
    else:
        src,_ = jp.inputs(a,a.split)
        for key,group in src.items():
            for s in group:
                yield key,s


def predictions(s,models):
    yield "flat",score.pitch_plan(s.units,s.samples,0,flat=True)
    yield "smooth",s.a
    yield "rule",score.pitch_plan(s.units,s.samples,0)
    for name,model in models.items():
        yield name,model.predict(s.units,s.samples,0)


def evaluate(a):
    torch.set_num_threads(a.threads)
    pooled,_ = jp.verified(a)
    models = dict(pooled=pooled["pooled"])
    proof = {}
    for folder in a.model:
        m,info = pitch_stage(folder,a.device)
        name = "neural"+str(info["selected"])
        if name in models:
            raise ValueError("Duplicate selected step")
        models[name],proof[name] = m,info
    if a.performance:
        anchor = m
        data = info["data"]
        for folder in a.performance:
            net,perf = ip.selected(folder)
            if perf["data"]!=data:
                raise ValueError("Inconsistent performance corpus")
            name = folder.name
            if name in proof:
                raise ValueError("Supply unique performance labels")
            proof[name] = perf
            performer = mu.Performer(net,a.device)
            for depth in a.depth:
                label = f"{name}@{a.center:.3f}/{depth:.3f}"
                models[label] = ip.Interpretation(performer,anchor,ip.Amounts(a.center,depth),phrasing=a.cadence)
    seen,groups = set(),defaultdict(list)
    for speaker,s in songs(a):
        key = speaker,s.name
        if key in seen:
            raise ValueError("Duplicate evaluation song")
        seen.add(key)
        groups[speaker].append({k:assess(s,p) for k,p in predictions(s,models)})
    if (len(groups),len(seen))!={"valid":(2,19),"test":(2,21),"external":(22,109)}[a.split]:
        raise ValueError("Incomplete evaluation split")
    keys = next(iter(groups.values()))[0].keys()
    summary = {sp:{k:macro([r[k] for r in rows]) for k in keys} for sp,rows in groups.items()}
    balanced = {k:macro([v[k] for v in summary.values()]) for k in keys}
    wins = {}
    for k in keys:
        rows = [r for g in groups.values() for r in g]
        wins[k] = {b:dict(songs=sum(r[k]["parts"]["all"]["mae"]<r[b]["parts"]["all"]["mae"] for r in rows),
                          singers=sum(g[k]["parts"]["all"]["mae"]<g[b]["parts"]["all"]["mae"]
                                      for g in summary.values())) for b in ("rule","pooled")}
    out = dict(format="utvocal.svs.singing.v1",split=a.split,proof=proof,script=sha256(Path(__file__)),
               pooled=sha256(a.frozen/"pooled.json"),pairing="equal songs per singer, equal singers",
               singers=len(groups),songs=len(seen),wins=wins,balanced=balanced,cadence=a.cadence)
    if a.split=="external":
        from experiments import kodoku_data
        out.update(credit=kodoku_data.CREDIT,held=sha256(a.held/"index.json"))
    else:
        out.update(by_singer=summary,credits=[jp.nit.CREDIT,jp.pjs.CREDIT])
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for opt,name in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs",
                         tuner="outputs/pitch/nit2/tuner.json",frozen="outputs/pitch/jointA",
                         held="data/eval-kodoku-v2").items():
        p.add_argument("--"+opt,type=Path,default=Path(name))
    p.add_argument("--model",type=Path,action="append",required=True)
    p.add_argument("--performance",type=Path,action="append")
    p.add_argument("--center",type=float,default=1.)
    p.add_argument("--cadence",choices=("original","release"),default="original")
    p.add_argument("--depth",type=float,nargs="+",default=[0.,1.])
    p.add_argument("--split",choices=("valid","test","external"),default="valid")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    return p


if __name__=="__main__":
    p = parser()
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or
            any(a.out.resolve().is_relative_to(f.resolve()) for f in
                [a.data,a.nit,a.pjs,a.frozen,a.held,*a.model])):
        p.error("Use a new local report outside inputs")
    output = evaluate(a)
    score_commands.save_report(a.out,output)
    for name,row in output["balanced"].items():
        print(name,*[round(row["parts"][k]["mae"],2) for k in ("all","edge","interior","legato","leap")],
              {k:round(row["held"][k],2) for k in ("observed","pred","gap")} if row["held"] else None)
