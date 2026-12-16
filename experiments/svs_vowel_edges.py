"""Paired local vowel diagnostic. Preserve the score-based metric.

Measure at the printed midpoint and an independently predicted vowel center
in the same audio. The second measure helps isolate timing effects but must
not replace the primary, written-time result. Only aggregate counts leave RAM.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import svs_score_audio as bench
from utvocal import acoustic as am,analysis_v2 as ac,score_commands
from utvocal.dsp import SR,HOP
from utvocal.joint import tract
from utvocal.provenance import sha256
from utvocal.svs import artifact,diction,runtime


def layout(items,marks,n):
    starts,ends,_,nuclei,finish,_ = am.timeline(items,marks)
    centers = (np.arange(n)+.5)*HOP
    selected = [i for i,m in enumerate(items) if m.nucleus in tract.VOWELS]
    labels = np.array([tract.VOWELS.index(items[i].nucleus) for i in selected])
    notes = np.array([items[i].midi for i in selected])
    events = list(diction.events(items,marks))
    rows = {e.nucleus:e for e in events}
    after = {e.start:e for e in events if e.connected}
    def window(lo,hi):
        mid = (lo+hi)/2
        radius = min(.05*SR,.25*(hi-lo))
        a,b = centers.searchsorted([mid-radius,mid+radius])
        if a>=b:
            raise ValueError("Vowel does not span any centers")
        return int(a),int(b)
    written,aligned,groups = [],[],[]
    for i,j in zip(selected,labels,strict=True):
        a,b = window(starts[i],ends[i])
        u,v = window(nuclei[i],finish[i])
        written.append((j,a,b))
        aligned.append((j,u,v))
        t = centers[a:b]
        risk = []
        if (e:=rows.get(nuclei[i])) and t[0] < e.nucleus+min(diction.POST*HOP,.40*(e.end-e.nucleus)):
            risk.append("release")
        if (e:=after.get(finish[i])) and t[-1]>=e.start-diction.PRE*HOP:
            risk.append("closure")
        ms = (ends[i]-starts[i])*1000./SR
        zone = "lt150" if ms<150 else "150-249" if ms<250 else "250-399" if ms<400 else "ge400"
        span = (finish[i]-nuclei[i])*1000./SR
        groups.append(("all","length/"+zone,"overlap/"+("+".join(risk) or "clean"),
                       "vowel/"+items[i].nucleus,"core/"+("lt100" if span<100 else "ge100"),
                       "right/"+(after[finish[i]].initial if finish[i] in after else "_")))
    return dict(written=written,aligned=aligned),labels,notes,groups


def predict(audio,windows,templates):
    frames = ac.analyze(np.pad(audio,(0,-len(audio)%(4*HOP))),version=ac.REFINED)
    def check(regions):
        env,ok = bench.panel.diag.features(frames,regions)
        return bench.panel.diag.retrieve(env,ok,templates)
    return {k:check(w) for k,w in windows.items()}


def aggregate(labels,groups,base,active):
    result = defaultdict(lambda:defaultdict(int))
    for i,(y,keys) in enumerate(zip(labels,groups,strict=True)):
        a,b = base["written"][i],active["written"][i]
        u,v = base["aligned"][i],active["aligned"][i]
        values = dict(n=1,off=a==y,on=b==y,lost=a==y and b!=y,gained=b==y and a!=y,
                      lost_but_aligned=a==y and b!=y and v==y,off_center=u==y,on_center=v==y,
                      center_lost=u==y and v!=y,center_gained=u!=y and v==y,rejected=b==tract.K)
        for k in keys:
            for m,r in values.items():
                result[k][m] += int(r)
    return {k:dict(v) for k,v in result.items()}


def run(a):
    torch.set_num_threads(2)
    engine = runtime.Engine(a.model,device=a.device)
    if engine.attacks is None:
        raise ValueError("Supply a model with a nonzero consonant network")
    gallery,deny = bench.templates(a.archive)
    _,sources = bench.local.reference(a.baseline,a.support,a.archive)
    engine.set_profile(bench.local.profiles(engine,a.tyc,sources,deny)["all"])
    totals = defaultdict(lambda:defaultdict(int))
    for singer in ("nit","pjs"):
        scores,_ = getattr(bench.songs,singer+"_inputs")(getattr(a,singer),a.split)
        for key,items in scores.items():
            s = bench.sheet(items)
            state = engine.preview(s)
            if state["lead"]:
                raise ValueError("Unexpected pickup")
            windows,labels,notes,groups = layout(items,engine.timing.predict(items),(s.samples+HOP-1)//HOP)
            net = engine.attacks
            try:
                engine.attacks = None
                initial = engine.prepare(s,state)
            finally:
                engine.attacks = net
            pred = engine.prepare(s,state)
            if not np.array_equal(initial.plan.pitch,pred.plan.pitch):
                raise ValueError("Changing the attack changed pitch")
            values = [predict(engine.synthesize(p),windows,gallery[notes]) for p in (initial,pred)]
            groups = [g+("singer/"+singer,) for g in groups]
            for k,v in aggregate(labels,groups,*values).items():
                for m,c in v.items():
                    totals[k][m] += c
            print(singer,key,totals["all"]["n"],flush=True)
    return dict(format="utvocal.svs.vowel_edges.v1",split=a.split,script=sha256(Path(__file__)),
                model=sha256(a.model/artifact.MANIFEST),credit=bench.paired_voice.CREDIT,results=dict(totals))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name,default in dict(nit="data/performance23",pjs="data/raw/pjs",tyc="data/tyc",
                             archive="data/raw/tyc-study/unofficial.zip",baseline="outputs/initial/A/original-A.json",
                             support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+name,type=Path,default=Path(default))
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or
            any(a.out.resolve().is_relative_to(k.resolve()) for k in (a.tyc,a.nit,a.pjs,a.model))):
        p.error("Use a fresh local report outside all model and data folders")
    report = run(a)
    score_commands.save_report(a.out,report)
    print(report["results"]["all"])
