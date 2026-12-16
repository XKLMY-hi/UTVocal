"""Post-hoc same-synthesizer pitch check on *jointly* detected audio windows.

Re-render the two frozen SVS score conditions and check their original counts
before intersecting detection masks. No reference waveform or measured F0
reaches synthesis. No voice data, contours or audio are written.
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

from experiments import compare_svs_songs as comparison,svs_score_audio as bench
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.provenance import sha256


def measure(y,frames,samples):
    x = np.pad(y[:samples],(0,max(0,samples-len(y))))
    tracks = bench.meters.meters(x)
    indices = ((frames+1)*HOP-bench.meters.WINDOW//2)//bench.meters.STEP
    if indices.min()<0 or indices.max()>=len(tracks):
        raise ValueError("Unmatched observation times")
    f = tracks[indices]
    return np.where(abs(f[:,0]-f[:,1])<=35.,f.mean(1),np.nan)


def overlap(x,y,reference,mask):
    if not (x.shape==y.shape==reference.shape==mask.shape and mask.dtype==bool and
            np.isfinite(reference[mask]).all()):
        raise ValueError("Expected comparable observations on a common clock")
    seen = mask & np.isfinite(x) & np.isfinite(y)
    if not seen.any():
        raise ValueError("No shared observations")
    a,b = (abs(z[seen]-reference[seen]) for z in (x,y))
    return dict(n=int(mask.sum()),shared=int(seen.sum()),
                rule=float(np.minimum(a,200.).mean()),auto=float(np.minimum(b,200.).mean()),
                uncapped_rule=float(a.mean()),uncapped_auto=float(b.mean()),
                hits_rule=int((a<=50.).sum()),hits_auto=int((b<=50.).sum()))


def paired(groups):
    contrasts = []
    for songs in groups:
        rows = []
        for song in songs:
            d = {}
            for name,r in song.items():
                d[name+".capped"] = r["rule"]-r["auto"]
                d[name+".uncapped"] = r["uncapped_rule"]-r["uncapped_auto"]
                d[name+".within50"] = 100.*(r["hits_auto"]-r["hits_rule"])/r["shared"]
            rows.append(d)
        contrasts.append(rows)
    counts = {}
    for song in [s for g in groups for s in g]:
        for k,v in song.items():
            row = counts.setdefault(k,dict(n=0,shared=0,hits_rule=0,hits_auto=0))
            for key in row:
                row[key] += v[key]
    return counts,comparison.paired(contrasts)


@torch.inference_mode()
def audit(a):
    torch.set_num_threads(2)
    start = time.perf_counter()
    reports = [json.loads(path.read_bytes()) for path in (a.rule,a.auto)]
    model = sha256(a.model/bench.artifact.MANIFEST)
    comparison.difference(*reports)
    for r,kind in zip(reports,("rule","model"),strict=True):
        if (r["format"]!="utvocal.svs.score_audio.v2" or r["renderer"]!="svs" or
                r["pitch"]!=kind or not r["independent_score"] or r["reference_pitch_supplied"] or
                r["model"]!=model or r["script"]!=sha256(Path(bench.__file__))):
            raise ValueError("Require comparable score-only SVS reports")
    engine = bench.runtime.Engine(a.model,device=a.device)
    _,deny = bench.templates(a.archive)
    _,sources = bench.local.reference(a.baseline,a.support,a.archive)
    engine.set_profile(bench.local.profiles(engine,a.tyc,sources,deny)["all"])
    groups = []
    split = reports[0]["split"]
    for singer in ("nit","pjs"):
        if sha256(a.data/singer/"index.json")!=reports[0]["source"][singer]:
            raise ValueError("Reference inventory changed")
        scores,_ = getattr(bench.songs,singer+"_inputs")(getattr(a,singer),split)
        targets = {r.key:r for r in bench.cache.read(a.data/singer,singer,split)}
        results = []
        for (key,items),left,right in zip(scores.items(),*(r["results"][singer]["songs"] for r in reports),strict=True):
            s = bench.sheet(items)
            if key!=left["key"] or bench.score.score_key(s)!=left["score"]:
                raise ValueError("Reordered or changed sheet")
            plan = engine.preview(s)
            rule = bench.score.pitch_plan(bench.am.units(items),s.samples,0)
            a0 = engine.prepare(s,dict(plan,cents_from_A4=rule.tolist()))
            a1 = engine.prepare(s,plan)
            other = np.arange(ac.CHANNELS)!=ac.PITCH
            if (plan["lead"] or not np.array_equal(a0.controls[:,other],a1.controls[:,other]) or
                    not np.array_equal(a0.plan.pitch,rule) or not np.array_equal(a1.plan.pitch,plan["cents_from_A4"])):
                raise ValueError("Unexpected difference outside the commanded pitch")
            signals = [engine.synthesize(v) for v in (a0,a1)]
            row = targets[key]
            song = bench.score_case(row,items)
            x,y = (measure(v,song.rows,row.samples) for v in signals)
            metrics = {}
            for part,mask in bench.singing.regions(song)[0].items():
                if not mask.any():
                    continue
                for z,prior in ((x,left),(y,right)):
                    if bench.distances(z,song.target,mask)!=prior["reference"][part]:
                        raise ValueError("Replayed measurements differ from the original reports")
                metrics[part] = overlap(x,y,song.target,mask)
            results.append(metrics)
            print(singer,len(results),round(time.perf_counter()-start,1),flush=True)
        groups.append(results)
    counts,effects = paired(groups)
    return dict(format="utvocal.svs.common_pitch.v1",model=model,split=split,
                reports=[sha256(a.rule),sha256(a.auto)],script=sha256(Path(__file__)),
                songs=sum(map(len,groups)),counts=counts,effects=effects,draws=comparison.ITERATIONS,
                positive="auto_is_better",other_controls_equal=True,seed=comparison.SEED)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,v in dict(tyc="data/tyc",data="data/joint-A",archive="data/raw/tyc-study/unofficial.zip",
                    nit="data/performance23",pjs="data/raw/pjs",baseline="outputs/initial/A/original-A.json",
                    support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+k,type=Path,default=Path(v))
    for key in ("rule","auto","model","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix!=".json" or any(args.out.resolve().is_relative_to(k.resolve())
            for k in (args.tyc,args.data,args.nit,args.pjs,args.archive.parent,args.model))):
        p.error("Use a fresh report outside model and data folders")
    report = audit(args)
    score_commands.save_report(args.out,report)
    print(report["counts"]["all"],report["effects"]["all.capped"])
