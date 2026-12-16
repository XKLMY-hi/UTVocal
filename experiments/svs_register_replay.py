"""Validation-only crossover of the commanded pitch and waveform checkpoint.

Use the same notated score, voice, expression, predicted timing and seed.
First reproduce the two original confusion matrices for each song. Move the
commanded F0 by one octave toward the other collection's register. Test both
the original template and a template evaluated at the edited note. Aggregate
only. No reference waveform or measured singer pitch enters the renderer.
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

from experiments import svs_score_audio as bench,svs_vowel_edges as edges
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.provenance import sha256


def counts(labels,first,last):
    if not (first.shape==last.shape==labels.shape and labels.ndim==1):
        raise ValueError("Mismatched predictions")
    total = np.zeros((bench.tract.K,bench.tract.K+1,bench.tract.K+1),dtype=np.int64)
    for vector,bound in ((labels,bench.tract.K),(first,bench.tract.K+1),(last,bench.tract.K+1)):
        if vector.dtype.kind not in "iu" or not np.all((vector>=0)&(vector<bound)):
            raise ValueError("Invalid target or classification")
    np.add.at(total,(labels,first,last),1)
    return total


def summarize(cube):
    n = bench.tract.K
    saved = np.array([cube[i,i,i] for i in range(n)])
    left,right = cube.sum(2),cube.sum(1)
    return dict(first=bench.vowel_report(left),last=bench.vowel_report(right),
                lost=(left.diagonal()-saved).tolist(),gained=(right.diagonal()-saved).tolist())


def classify(engine,p,windows,gallery,keys,shift):
    audio = engine.synthesize(p)
    frames = ac.analyze(np.pad(audio,(0,-len(audio)%(4*HOP))),version=ac.REFINED)
    env,valid = bench.panel.diag.features(frames,windows)
    def read(delta):
        if not np.all((keys+delta>=0)&(keys+delta<len(gallery))):
            raise ValueError("Extrapolated template index")
        return bench.panel.diag.retrieve(env,valid,gallery[keys+delta])
    return read(0),read(shift)


def check_pair(paths,reports):
    if len(paths)!=2 or len(reports)!=2:
        raise ValueError("Expected two models with their original validation reports")
    for path,r in zip(paths,reports,strict=True):
        if (r["split"]!="valid" or r["renderer"]!="svs" or r["pitch"]!="model" or
                not r["independent_score"] or r["reference_pitch_supplied"] or
                r["model"]!=sha256(path/bench.artifact.MANIFEST) or r["script"]!=sha256(Path(bench.__file__))):
            raise ValueError("Specify matching score-only validation reports")
    if reports[0]["source"]!=reports[1]["source"] or reports[0]["model"]==reports[1]["model"]:
        raise ValueError("Need two distinct exports measured on the same split")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    reports = [json.loads(p.read_bytes()) for p in a.report]
    check_pair(a.model,reports)
    engines = [bench.runtime.Engine(k,device=a.device) for k in a.model]
    if engines[0].balance!=engines[1].balance or engines[0].proof["timing"]!=engines[1].proof["timing"]:
        raise ValueError("Different timing or band balance")
    gallery,deny = bench.templates(a.archive)
    _,sources = bench.local.reference(a.baseline,a.support,a.archive)
    voice = bench.local.profiles(engines[0],a.tyc,sources,deny)["all"]
    for engine in engines:
        engine.set_profile(voice)
    results = {}
    for singer,shift in (("nit",-12),("pjs",12)):
        scores,_ = getattr(bench.songs,singer+"_inputs")(getattr(a,singer),"valid")
        totals = defaultdict(int)
        for (key,items),left,right in zip(scores.items(),*(r["results"][singer]["songs"] for r in reports),strict=True):
            s = bench.sheet(items)
            if any(key!=r["key"] or bench.score.score_key(s)!=r["score"] for r in (left,right)):
                raise ValueError("Changed score")
            clock = engines[0].timing.predict(items)
            regions,labels,notes,_ = edges.layout(items,clock,(s.samples+HOP-1)//HOP)
            plans = [e.preview(s) for e in engines]
            original = np.asarray(plans[0]["cents_from_A4"],np.float32)
            curves = []
            stable = None
            for delta in (0,shift):
                pitch = original+100*delta
                pair = []
                for e,plan in zip(engines,plans,strict=True):
                    if plan["lead"] or not np.array_equal(plan["cents_from_A4"],original):
                        raise ValueError("Different automatic pitch")
                    prepared = e.prepare(s,dict(plan,cents_from_A4=pitch.tolist()))
                    other = np.delete(prepared.controls,ac.PITCH,axis=1)
                    if stable is None:
                        stable = other.copy()
                    if not np.array_equal(prepared.plan.pitch,pitch) or not np.array_equal(other,stable):
                        raise ValueError("Non-pitch controls changed")
                    pair.append(classify(e,prepared,regions["written"],gallery,notes,delta))
                curves.append(pair)
            base,edited = curves
            v = counts(labels,base[0][0],base[1][0])
            replay = summarize(v)
            if replay["first"]!=left["vowels"] or replay["last"]!=right["vowels"]:
                raise ValueError("Original vowel measurements did not reproduce")
            totals["original"] += v
            for i,where in enumerate(("fixed_template","shifted_template")):
                totals[where] += counts(labels,edited[0][i],edited[1][i])
                for j,arm in enumerate(("first","last")):
                    totals[arm+"_to_"+where] += counts(labels,base[j][0],edited[j][i])
            print(singer,key,int(totals["original"].sum()),flush=True)
        results[singer] = dict(songs=len(scores),shift_semitones=shift,
                               comparisons={k:summarize(v) for k,v in totals.items()})
    return dict(format="utvocal.svs.register_replay.v1",split="valid",seed=421,device=a.device,
                credit=bench.paired_voice.CREDIT,script=sha256(Path(__file__)),protocol=sha256(Path(edges.__file__)),
                reports=[sha256(k) for k in a.report],models=[r["model"] for r in reports],
                other_controls_equal=True,vowels=list(bench.tract.VOWELS),results=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,v in dict(tyc="data/tyc",archive="data/raw/tyc-study/unofficial.zip",nit="data/performance23",
                    pjs="data/raw/pjs",baseline="outputs/initial/A/original-A.json",
                    support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+k,type=Path,default=Path(v))
    for key in ("model","report"):
        p.add_argument("--"+key,type=Path,nargs=2,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix!=".json" or any(args.out.resolve().is_relative_to(k.resolve())
            for k in (args.tyc,args.nit,args.pjs,args.archive.parent,*args.model))):
        p.error("Use a new local report outside voice and model directories")
    score_commands.save_report(args.out,run(args))
