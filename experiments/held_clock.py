"""Does the new duration model change the delivered waveform on held singers?

Reproduce the original 21-singer run before comparing it to the independently
refined timeline. Score both the written clock and the predicted boundary,
without ever giving an observed boundary to the generator. Evaluation only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import initial_probe as ip, held_audio as base, phrase_audio as pa
from utvocal.dsp import HOP
from utvocal.joint import render
from utvocal.provenance import sha256


jh = base.jh


def onset_ids(moras,events,predicted,n):
    if len(moras)!=len(events) or any(len(v)!=len(moras) for v in predicted.values()):
        raise ValueError("Every score event requires both treatment clocks")
    result = {"truth":[],"written":[],**{k:[] for k in predicted}}
    labels,omitted = [],0
    for i,(m,e) in enumerate(zip(moras,events,strict=True)):
        index = ip.CANONICAL.get((m.initial,m.nucleus))
        if index is None:
            continue
        marks = dict(truth=e.nucleus[1],written=m.start,**{k:a[i] for k,a in predicted.items()})
        positions = {k:round(v/HOP)+ip.OFFSETS for k,v in marks.items()}
        if any(a.min()<0 or a.max()>=n for a in positions.values()):
            omitted+=1
            continue
        for k,v in positions.items():
            result[k].append(v)
        labels.append(index)
    return np.asarray(labels,int),{k:np.asarray(v,int) for k,v in result.items()},omitted


def onset_score(meter,frames,y):
    d = meter.classify(ip.features(frames)).argmax(1)
    return ip.matrix(y,d)


def onsets(meter,reference,waves,y,position):
    if not len(y):
        return {}
    out = {k:onset_score(meter,reference[position[k]],y) for k in ("truth","written")}
    for name,wav in waves.items():
        # Each center is analyzed only once, with full neighboring audio.
        both = np.stack([position["written"],position[name]])
        ii,inverse = np.unique(both,return_inverse=True)
        samples = pa.analyze(wav,ii)[inverse.reshape(both.shape)]
        for arm,z in zip(("written","predicted"),samples,strict=True):
            out[name+"/"+arm] = onset_score(meter,z,y)
    return out


def generate(plan,script,spans,nuclei,voice,bank,models):
    _,_,codec,texture,upper,carriers = models
    pred = base.upstream(plan,script,spans,nuclei,voice,bank)
    samples,pieces = pa.audio(pred,codec,texture,upper,{"limit":carriers["limit"]})
    return pred,samples["limit"],len(pieces)


def evaluated(song,tab,banks,models,updated,previous,meter):
    voice,tuner = models[:2]
    pairs = [(m,e) for e in song.row.events if (m:=jh.kd.general.item(e)) is not None]
    moras = tuple(m for m,_ in pairs)
    clocks = {name:jh.sc.design(moras,worker.timing,tuner) for name,worker in
              (("old",voice),("new",updated))}
    n = len(song.frames)
    rows,local = pa.indices(tab["windows"],n)
    movement = pa.motion(song.frames[rows],local)
    systems = {"old":("old",voice),"timing_only":("new",voice),"new":("new",updated)}
    generated,detail,counts = {},{},{}
    for name,(clock,engine) in systems.items():
        settings = clocks[clock]
        pred,wav,pieces = generate(*settings,engine,banks["own"],models)
        aligned = pa.align(wav,pred,n)
        counts[name] = pieces
        generated[name] = aligned
        desc,correct = base.analysis(tab,pa.analyze(aligned,rows),local,movement)
        desc["pitch"] = pa.evidence(aligned,tab["windows"],pred)
        desc["peak"] = float(abs(wav).max())
        if name=="old":
            old = previous["results"]["limit"]
            if (desc["pitch"]!=old["pitch"] or desc["labels"]!=old["labels"]
                    or abs(desc["scores"]["window_db"]-old["scores"]["window_db"])>.0005):
                raise ValueError("Frozen PCM baseline did not reproduce")
            for key in ("swap_db","swap_win"):
                if key in old["scores"]:
                    desc["scores"][key] = old["scores"][key]
        elif "other" in banks and name=="new":
            rival,other,_ = generate(*settings,engine,banks["other"],models)
            other = pa.analyze(pa.align(other,rival,n),rows)
            _,error = base.analysis(tab,other,local,movement)
            delta = error-correct
            desc["scores"].update(swap_db=float(delta.mean()),swap_win=float(.5+.5*np.sign(delta).mean()))
        detail[name] = desc
    labels,positions,missed = onset_ids(moras,[e for _,e in pairs],{k:clocks[k][-1] for k in clocks},n)
    subset = {k:generated[k] for k in clocks}
    scored = onsets(meter,song.frames,subset,labels,positions)
    return dict(singer=previous["singer"],key=song.row.key,results=detail,segments=counts,
                omitted=missed,attacks=scored,windows=len(tab["windows"]))


def assemble(rows):
    names = next(r["attacks"] for r in rows if r["attacks"])
    result = {}
    for name in names:
        data = [r["attacks"][name] for r in rows if r["attacks"]]
        c = np.sum([d["confusion"] for d in data],0)
        number = c.sum(1)
        if (number==0).any():
            raise ValueError("Expected all initial categories")
        result[name] = dict(total=int(c.sum()),correct=int(c.trace()),balanced=float((c.diagonal()/number).mean()),
                            confusion=c.tolist())
    return result


def run(a):
    started = time.perf_counter()
    old,proof,models = base.prepare(a)
    prior = json.loads(a.audio.read_text(encoding="utf8"))
    if (prior["proof"]["script"]!=sha256(Path(base.__file__)) or prior["smoke"]
            or prior["device"]!=a.device
            or any(proof["inputs"][k]!=v for k,v in prior["proof"]["inputs"].items())):
        raise ValueError("Only use the full matching frozen baseline")
    updated = render.Engine(a.updated,a.field,a.updated_timing,a.tuner,correction="mean75",device=a.device)
    meter = ip.Probe.read(a.probe,a.device)
    earlier = {r["key"]:r for r in prior["cases"]}
    if set(earlier)!=set(old):
        raise ValueError("Different held cohorts")
    data = {r.key:r for r in jh.kd.kd.read(a.held)}
    seen = Counter()
    panels,_ = jh.groups({k:jh.kd.observe(v,seen) for k,v in data.items()})
    voice = models[0]
    proj = voice.prior.projection
    out = []
    for i,case in enumerate(panels):
        case.check()
        match = jh.rival(case,panels)
        banks = dict(own=proj.bank(proj.field.prepare(case.sparse)))
        if match:
            if match.singer==case.singer or set(case.targets)&set(match.references):
                raise ValueError("Invalid reference swap")
            banks["other"] = proj.bank(proj.field.prepare(match.sparse))
        questions = {k:jh.Query.make(data[k],voice.timing,voice.tuner) for k in case.targets}
        tables = jh.test_windows(questions)
        for k,s in questions.items():
            r = earlier[k]
            if (case.singer,case.fold,case.register,match.singer if match else None)!=(
                    r["singer"],r["fold"],r["register"],r["rival"]):
                raise ValueError("Reference assignment changed")
            out.append(evaluated(s,tables[k],banks,models,updated,r,meter))
        print(i+1,len(out),round(time.perf_counter()-started,1),flush=True)
    if (len(out)!=101 or {r["key"] for r in out}!=set(earlier)
            or sum(r["windows"] for r in out)!=9574):
        raise ValueError("Incomplete held song evaluation")
    return dict(proof=proof,script=sha256(Path(__file__)),probe=sha256(Path(ip.__file__)),
                device=a.device,credit=jh.kd.kd.CREDIT,cases=out,summary=jh.summarize(out),
                attacks=assemble(out),seconds=time.perf_counter()-started)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("joint-model","field","timing","tuner","intonation","checkpoint","code-model","upper-model",
              "held","prior","audio","updated","updated-timing","probe","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".json" or a.out.resolve().is_relative_to(a.held.resolve()):
        p.error("Choose a new report outside the research data")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
