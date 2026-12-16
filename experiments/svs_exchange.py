"""Private paired audit with exactly the same automatic pitch for both engines.

The stronger classic control additionally receives the SVS syllable targets
and a bounded post-mix gain calculated from *its own* PCM. Neither the UTAU
processes nor the SVS engine receive the reference performance. Each control
is measured on the full waveform. Do not save voice data, curves or audio.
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

from experiments import compare_svs_songs as paired,svs_diction as diction,svs_dynamics as dyn
from experiments import svs_score_audio as bench,vocal_phrases as phrases
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.svs import accent,artifact,runtime,storage


ARMS = ("classic_pitch","classic_pitch_accent","svs")
DYNAMICS = ("env10","env80","env160","level10","level80","level160",
            "brightness10","brightness80","level_pulse","env_pulse","pitch_am")


def analyze(x):
    return ac.analyze(np.pad(x,(0,-len(x)%(4*HOP))),version=ac.REFINED)


def adjust(x,frames,items,marks,goals,amount):
    """Smoothly apply the same predicted dB targets, never a reference envelope."""
    if len(x)>len(frames)*HOP or not np.isfinite(x).all():
        raise ValueError("Expected complete classic waveform and its analyzed levels")
    post = accent.apply(frames,items,marks,0,goals,amount)
    log_ratio = (post[:,ac.LEVEL]-frames[:,ac.LEVEL])*5.
    if (abs(log_ratio)*20./np.log(10.)>8.001).any():
        raise ValueError("Unfair gain outside the selected accent range")
    pos = (np.arange(len(log_ratio))+.5)*HOP
    curve = np.interp(np.arange(len(x))+.5,pos,log_ratio)
    return (x*np.exp(curve)).astype(np.float32)


def match(meter,frames,labels,locations):
    scores = meter.classify(diction.ip.features(diction.windows(frames,locations)))
    if scores.shape!=(len(labels),len(diction.ip.ROWS)) or not np.isfinite(scores).all():
        raise ValueError("Invalid acoustic row logits")
    return scores


def evidence(r):
    scores = paired.values(r)
    scores["initial_hit"] = 100.*r["consonants"]["correct"]/r["consonants"]["n"]
    for k,vals in r["dynamics"].items():
        scores["dyn_"+k] = -vals["mae"]
    return scores


def differences(results,a,b):
    groups = []
    for singer in ("nit","pjs"):
        group = []
        for song in results[singer]["songs"]:
            first,last = (song["arms"][k] for k in (a,b))
            if (first["consonants"]["n"]!=last["consonants"]["n"] or
                    first["vowels"]["total"]!=last["vowels"]["total"] or
                    first["held"]["eligible"]!=last["held"]["eligible"] or
                    any(last["dynamics"][k]["n"]!=v["n"] for k,v in first["dynamics"].items()) or
                    {k:v["n"] for k,v in first["reference"].items()}!=
                    {k:v["n"] for k,v in last["reference"].items()}):
                raise ValueError("Unequal eligible reference windows")
            left,right = evidence(first),evidence(last)
            group.append({k:right[k]-left[k] for k in left.keys()&right.keys()})
        groups.append(group)
    return paired.paired(groups)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    start = time.perf_counter()
    bench.original.check_executables(a.engine,a.wavtool)
    engine = runtime.Engine(a.model,device=a.device)
    if engine.accent is None:
        raise ValueError("Require the validated score intensity predictor")
    meter = diction.ip.Probe.read(a.probe,a.device)
    gallery,deny = bench.templates(a.archive)
    _,sources = bench.local.reference(a.baseline,a.support,a.archive)
    engine.set_profile(bench.local.profiles(engine,a.tyc,sources,deny)["all"])
    inventory = bench.scan(a.tyc)
    totals,seen = defaultdict(list),set()
    groups = {}
    for singer in ("nit","pjs"):
        scores,_ = getattr(bench.songs,singer+"_inputs")(getattr(a,singer),a.split)
        targets = {r.key:r for r in bench.cache.read(a.data/singer,singer,a.split)}
        songs = []
        dynamics = defaultdict(lambda:defaultdict(list))
        for key,items in scores.items():
            sheet = bench.sheet(items)
            state = engine.preview(sheet)
            if state["lead"]:
                raise ValueError("Unexpected pickup")
            marks = engine.timing.predict(items)
            pitch = np.asarray(state["cents_from_A4"],np.float32)
            goals = accent.edits(state,len(items))
            p = engine.prepare(sheet,state)
            if not np.array_equal(p.plan.pitch,pitch):
                raise ValueError("Pitch changed after the preview")
            sound = engine.synthesize(p)
            original,stats = bench.classic(a,inventory,sheet,pitch)
            seen.update(stats.pop("sources"))
            if deny&seen or len(original)!=sheet.samples or sound.shape!=original.shape:
                raise ValueError("Voice material overlap or mismatched duration")
            raw = analyze(original)
            post = adjust(original,raw,items,marks,goals,engine.metadata["accent"]["amount"])
            signals = dict(zip(ARMS,(original,post,sound),strict=True))
            # Only scoring has access to the held audio from this point on.
            row = targets[key]
            ref = bench.score_case(row,items)
            labels,loc = diction.locations(items,marks)
            regions = list(dyn.intervals(row,items,marks,len(p.controls)))
            local = {}
            times = {"human":dyn.changes(row.frames,regions)}
            points = phrases.landmarks(row.frames,items)
            times["human"].update(phrases.measure(row.frames,points))
            totals["human"].append((labels,match(meter,row.frames,labels,loc["beat"])))
            for arm,x in signals.items():
                local[arm] = bench.analyze(row,ref,x,pitch,items,gallery)
                frames = raw if arm=="classic_pitch" else analyze(x)
                logits = match(meter,frames,labels,loc["beat"])
                totals[arm].append((labels,logits))
                local[arm].update(peak=float(abs(x).max()),consonants=dict(
                    n=len(labels),correct=int((logits.argmax(1)==labels).sum())))
                times[arm] = dyn.changes(frames,regions)
                times[arm].update(phrases.measure(frames,points))
            for arm,samples in times.items():
                for k,values in samples.items():
                    dynamics[arm][k].extend(values)
            study = dyn.compare(times)
            for arm in ARMS:
                local[arm]["dynamics"] = {k:r for k,r in study[arm].items()
                                          if k in DYNAMICS or k.startswith(("shape_","tilt_"))}
            songs.append(dict(key=key,score=bench.score.score_key(sheet),arms=local,
                              preview=storage.digest([pitch.tolist(),goals.tolist()]),**stats))
            print(singer,key,len(items),round(time.perf_counter()-start,1),flush=True)
        summary = {k:bench.reduce([s["arms"][k] for s in songs]) for k in ARMS}
        groups[singer] = dict(songs=songs,summary=summary,dynamics=dyn.compare(dynamics))
    entries = [s for g in groups.values() for s in g["songs"]]
    if len(entries)!={"valid":19,"test":21}[a.split] or len(set(r["score"] for r in entries))!=len(entries):
        raise ValueError("Incomplete independent score comparison")
    balanced = {k:bench.reduce([g["summary"][k] for g in groups.values()]) for k in ARMS}
    changes = {left+" -> "+right:differences(groups,left,right)
               for i,left in enumerate(ARMS) for right in ARMS[i+1:]}
    return dict(format="utvocal.svs.exchange.v1",split=a.split,notes=sum(s["notes"] for s in entries),
                joint_pitch=True,reference_used_for_synthesis=False,neural_support=len(sources),
                classic_support=len(seen),credit=bench.paired_voice.CREDIT,seconds=time.perf_counter()-start,
                model=sha256(a.model/artifact.MANIFEST),script=sha256(Path(__file__)),
                tools=[sha256(a.engine),sha256(a.wavtool)],probe=sha256(a.probe),
                protocol={m.__name__:sha256(Path(m.__file__)) for m in
                          (diction,dyn,bench,bench.original,paired,accent,diction.ip,phrases)},
                sources={s:sha256(a.data/s/"index.json") for s in groups},
                results=groups,balanced=balanced,paired=changes,bootstraps=paired.ITERATIONS,
                dynamics=dyn.reduce([g["dynamics"] for g in groups.values()]),
                consonants={k:diction.summarize(v) for k,v in totals.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,default in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs",
         tyc="data/tyc",archive="data/raw/tyc-study/unofficial.zip",engine="D:/UTAU/resampler.exe",
         wavtool="D:/UTAU/wavtool.exe",baseline="outputs/initial/A/original-A.json",
         support="outputs/initial/A/paired-A.json",probe="outputs/initial/A/probe.pt").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or any(a.out.resolve().is_relative_to(k.resolve())
            for k in (a.tyc,a.data,a.nit,a.pjs,a.engine.parent,a.wavtool.parent,a.model))):
        p.error("Choose a new local output outside all model, data and tool folders")
    doc = run(a)
    score_commands.save_report(a.out,doc)
    for k,b in doc["balanced"].items():
        print(k,doc["consonants"][k]["correct"],b["strength"]["correlation"],b["vowels"]["hit"],
              b["reference"]["all"]["penalty"])
