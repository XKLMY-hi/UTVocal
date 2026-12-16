"""Local cross-song timbre transfer and manual transposition on unseen singers.

Import independent five-vowel sets and also hide the requested vowel. Evaluate
the waveform after the 48 kHz generator, including whether swapping the two
singer labels would reduce the error. The written beat and commanded F0 are
identical for every voice in a matched comparison. Save aggregates only.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import kodoku_refs as kr
from utvocal import analysis_v2 as ac,japanese,score,score_commands
from utvocal.dsp import HOP,SR
from utvocal.joint.profile import Profile
from utvocal.provenance import sha256
from utvocal.svs import artifact,runtime
from utvocal.timbre import centered


def test_score(midi):
    notes = []
    for i,v in enumerate(kr.VOWELS):
        start = (40+128*i)*HOP
        notes.append(score.Note(japanese.KANA[v],int(midi),start,start+96*HOP))
    return score.Score(tuple(notes),notes[-1].end+40*HOP)


def profiles(engine,refs):
    if (tuple(r.vowel for r in refs)!=tuple(kr.VOWELS) or len({r.source for r in refs})!=kr.V):
        raise ValueError("Use separate and complete vowel evidence")
    def make(skip):
        selected = [r for r in refs if r.vowel!=skip]
        return Profile.fit(engine.projection.field,engine.proof["field"],selected)
    full = make(None)
    partial = [make(v) for v in kr.VOWELS]
    if not all(sum(p.coverage)==kr.V-1 and p.coverage[i]==0 for i,p in enumerate(partial)):
        raise ValueError("Requested vowel entered support")
    return full,partial


def readout(frames,sheet,midi):
    estimates,hit,all_frames = [],0,0
    for m in sheet.notes:
        # Every written vowel gets the same fixed central 200 ms.
        a = m.start//HOP+28
        p = frames[a:a+40]
        if len(p)!=40 or not np.isfinite(p).all():
            raise ValueError("Missing generated vowel")
        estimates.append(centered(p[:,ac.ENV].mean(0,dtype=float)))
        active = (p[:,ac.STRENGTH]>.7)&(p[:,ac.LEVEL]>-1.)
        hit += int((active&(abs(p[:,ac.PITCH]-100.*(midi-69.))<=50.)).sum())
        all_frames += len(p)
    return np.stack(estimates),hit,all_frames


def render(engine,sheet,preview,profile,midi):
    engine.set_profile(profile)
    pitch = np.full(len(preview["cents_from_A4"]),100.*(midi-69.),np.float32)
    pred = engine.prepare(sheet,dict(preview,cents_from_A4=pitch.tolist()))
    if pred.plan.lead or not np.array_equal(pred.plan.pitch,pitch):
        raise ValueError("Unexpected onset or changed F0")
    audio = engine.synthesize(pred)
    measured = ac.analyze(audio,version=ac.REFINED)
    return readout(measured,sheet,midi),readout(pred.controls,sheet,midi)[0]


def summary(rows):
    if not rows:
        return None
    def value(arm,key):
        return kr.general.cluster((r["singer"],r["systems"][arm][key]) for r in rows).mean(axis=0)
    arms = {}
    for arm in rows[0]["systems"]:
        rel = kr.general.compare(rows,lambda r,k:r["systems"][k]["mae"],arm,"bare")
        rel["cells"] = rel.pop("songs")
        arms[arm] = dict(mae=float(value(arm,"mae")),vowel=float(value(arm,"vowels")/kr.V),
                         by_vowel=value(arm,"hits").tolist(),margin=float(value(arm,"margin")),
                         versus_generic=rel)
    return dict(cells=len(rows),singers=len({r["singer"] for r in rows}),systems=arms)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    engine = runtime.Engine(a.model,device=a.device)
    songs,coverage = kr.catalog(a.data)
    if len(songs)!=109 or len({k.split("__")[0] for k in songs})!=22:
        raise ValueError("Incomplete external voice evaluation")
    panels = list(kr.panels(songs))
    if len(panels)!=44:
        raise ValueError("Use both directions of each split")
    rows,outputs,truth = [],[],[]
    bare,sheets = {},{}
    pitch = defaultdict(lambda:np.zeros(2,np.int64))
    def inputs(note):
        if note not in sheets:
            s = test_score(note)
            sheets[note] = (s,engine.preview(s))
        return sheets[note]
    tic = time.perf_counter()
    for ix,(singer,fold,_,_,src,source_ids,dst,target_ids) in enumerate(panels):
        for source in source_ids:
            full,partial = profiles(engine,kr.supports(src,source))
            for target in target_ids:
                reference,_ = kr.targets(dst,target)
                if target not in bare:
                    bare[target] = render(engine,*inputs(target),None,target)[0]
                neutral,h,n = bare[target]
                pitch["bare"] += h,n
                (current,h,n),control = render(engine,*inputs(target),full,target)
                pitch["full"] += h,n
                if source==target:
                    manual = current
                else:
                    (manual,h,n),_ = render(engine,*inputs(source),full,target)
                pitch["manual"] += h,n
                absent = []
                for j,model in enumerate(partial):
                    (generated,_,_),_ = render(engine,*inputs(target),model,target)
                    absent.append(generated[j])
                values = dict(bare=neutral,full=current,omitted=np.stack(absent),
                              manual=manual,controls=control)
                rows.append(dict(singer=singer,fold=fold,source=source,target=target,
                                 systems={k:kr.measures(v,reference) for k,v in values.items()}))
                outputs.append(values)
                truth.append(reference)
        if (ix+1)%4==0:
            print("folds",ix+1,"cells",len(rows),"seconds",round(time.perf_counter()-tic,2),flush=True)
    pairs = kr.identity(rows,outputs,truth)
    sensitivity = kr.sensitivity(rows,outputs)
    scatter = {k:float(kr.general.cluster((r["singer"],r["systems"][k]["sd"])
                                           for r in sensitivity).mean()) for k in outputs[0]} if sensitivity else {}
    groups = {"all":rows,"same":[r for r in rows if r["source"]==r["target"]],
              "transfer":[r for r in rows if r["source"]!=r["target"]],
              "six_or_more":[r for r in rows if abs(r["source"]-r["target"])>=6]}
    return dict(format="utvocal.svs.transfer.v1",script=sha256(Path(__file__)),vowels=kr.VOWELS,
                protocol=sha256(Path(kr.__file__)),data=sha256(a.data/"index.json"),credit=kr.kd.CREDIT,
                model=sha256(a.model/artifact.MANIFEST),coverage=coverage,
                pitch={k:dict(within50=int(h),frames=int(n)) for k,(h,n) in pitch.items()},
                groups={k:summary(g) for k,g in groups.items()},assignment=kr.paired_summary(pairs),
                sensitivity=dict(cells=len(sensitivity),sd_db=scatter))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/eval-kodoku-v2"))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or
            any(a.out.resolve().is_relative_to(path.resolve()) for path in (a.model,a.data))):
        p.error("Use a fresh local report")
    report = run(a)
    score_commands.save_report(a.out,report)
    for group,r in report["groups"].items():
        if r is not None:
            print(group,r["cells"],r["singers"],{k:[round(s["mae"],3),round(s["vowel"],3)]
                                                for k,s in r["systems"].items()})
    print(report["assignment"])
