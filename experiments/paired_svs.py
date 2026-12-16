"""Local-only numerical continuity check against the frozen 152-vowel UTAU panel.

The UTAU reference scores and the V2 scores were previously computed on
this computer. No original binaries are launched and no snippets or private
parameters are saved. All systems receive the measured F0 and transcription.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import paired_original as comparison, paired_voice as paired
from experiments import paired_contrast as contrast, phrase_audio
from utvocal import analysis_v2,score,score_commands
from utvocal.dsp import HOP
from utvocal.joint import tract
from utvocal.joint.profile import Profile
from utvocal.provenance import sha256
from utvocal.svs import artifact,runtime


# Only the pre-existing aggregate measurements are reused. No per-window
# preference or win count can be obtained by subtracting two aggregates.
REFERENCE = "9dc4db5a49f596cb01b7b7835698e202b8a07db969cc596fa46050556a70f111"
METRICS = ("total","db","rejected","macro_db","motion","actual","motion_error",
           "across","within","measured","hit","mae")


def reference(file,support,archive):
    if sha256(file)!=REFERENCE:
        raise ValueError("Expected the archived local UTAU comparison report")
    baseline = json.loads(file.read_text(encoding="utf8"))
    if (baseline["script"]!=sha256(Path(comparison.__file__))
            or baseline["proof"]["archive"]!=sha256(archive)
            or baseline["proof"]["previous"]!=sha256(support)
            or any(baseline["helpers"][m.__name__]!=sha256(Path(m.__file__))
                   for m in (paired,contrast,phrase_audio,analysis_v2,score))):
        raise ValueError("The common transcription, reference recordings or analyzer changed")
    sources = json.loads(support.read_text(encoding="utf8"))["reference"]["all"]["sources"]
    out = {}
    for label in ("original","unit","clock","generic","single"):
        condition = baseline["summary"][label]
        out[label] = {k:{name:condition[k][name] for name in METRICS} for k in ("all",*tract.VOWELS)}
    if len(set(sources))!=20 or any(x["all"]["common"]!=152 for x in baseline["summary"].values()):
        raise ValueError("Reference pitch or coverage changed")
    return out,sources


def profiles(engine,path,expected,queries):
    report = paired.scan(path)
    found = []
    for suffix in paired.ORDINARY:
        refs,skips = paired.bt.collect(path,report,suffix=suffix)
        if skips or tuple(x.vowel for x in refs)!=tuple(tract.VOWELS):
            raise ValueError("Need complete four-register support")
        if suffix=="_G4":
            single = refs
        found.extend(refs)
    if [r.source for r in found]!=expected or set(expected)&set(queries):
        raise ValueError("Different voice recordings or reuse of an evaluation take")
    def make(rows):
        return Profile.fit(engine.projection.field,engine.proof["field"],rows)
    full = make(found)
    return dict(all=full,single=make(single),generic=None)


def render_one(engine,s,pitch,*,variation=0.,seed=421):
    plan = dict(engine.preview(s),cents_from_A4=pitch.tolist())
    prepared = engine.prepare(s,plan,variation=variation,seed=seed)
    if prepared.plan.lead or not np.array_equal(prepared.plan.pitch,pitch):
        raise ValueError("Unexpected change in shared pitch or clock")
    y = engine.synthesize(prepared,seed=seed)
    if y.shape!=(len(pitch)*HOP,):
        raise ValueError("Clock changed during synthesis")
    pad = comparison.PAD*HOP
    return y[pad:-pad],prepared.controls[comparison.PAD:-comparison.PAD]


def pre_vocoder(controls,tab):
    """Inspect the front end without claiming its conditioning F0 was measured."""
    env,ok = paired.jp.diag.features(controls,tab["windows"])
    estimate = paired.jp.diag.retrieve(env,ok,tab["templates"])
    return dict(env=env,ok=ok,pred=estimate,db=abs(env-tab["truth"]).mean(-1)*tract.DB,
                motion=phrase_audio.motion(controls,tab["windows"]),cents=np.full(len(ok),np.nan))


def aggregate(rows,tables,values):
    labels = np.concatenate([t["labels"] for t in tables])
    takes = np.concatenate([np.repeat(r.name,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    truth = np.vstack([t["truth"] for t in tables])
    notes = np.concatenate([t["midi"] for t in tables])
    motion = np.concatenate([phrase_audio.motion(r.frames,t["windows"]) for r,t in zip(rows,tables,strict=True)])
    gallery,complete = contrast.local_gallery(truth,labels,notes,takes)
    if len(labels)!=152 or not complete.all() or len(np.unique(takes))!=9:
        raise ValueError("Different target windows")
    masks = dict(all=np.ones(len(labels),bool),**{c:labels==i for i,c in enumerate(tract.VOWELS)})
    result = {}
    for name,records in values.items():
        v = {k:np.concatenate([item[k] for item in records]) for k in ("env","ok","pred","db","cents","motion")}
        within = paired.jp.diag.retrieve(v["env"],v["ok"],gallery)
        summary = {}
        for key,m in masks.items():
            ok = m&np.isfinite(v["cents"])
            summary[key] = dict(total=int(m.sum()),rejected=int((~v["ok"][m]).sum()),
                                db=float(v["db"][m].mean()),
                                macro_db=float(np.mean([v["db"][m&(labels==j)].mean() for j in np.unique(labels[m])])),
                                across=int((v["pred"][m]==labels[m]).sum()),within=int((within[m]==labels[m]).sum()),
                                motion=float(v["motion"][m].mean()),actual=float(motion[m].mean()),
                                motion_error=float(abs(v["motion"]-motion)[m].mean()),
                                measured=int(ok.sum()),hit=int((v["cents"][m]<=50).sum()),
                                mae=float(v["cents"][ok].mean()) if ok.any() else None)
        result[name] = summary
    return result

def run(a):
    torch.set_num_threads(a.threads)
    start = time.perf_counter()
    base,expected = reference(a.baseline,a.support,a.archive)
    engine = runtime.Engine(a.model,device=a.device)
    if engine.metadata["recipe"]["name"]=="fixture":
        raise ValueError("Use a real-data rehearsal or trained pair")
    rows = paired.read(a.archive)
    tables = paired.analyze(rows)
    voices = profiles(engine,a.tyc,expected,{r.source for r in rows})
    plans = {k:(v,0.,421) for k,v in voices.items()}
    if a.flow:
        plans.update({f"flow{seed}":(voices["all"],.25,seed) for seed in (421,422,423,424)})
    outputs = defaultdict(list)
    for row,tab in zip(rows,tables,strict=True):
        s,pitch,_ = comparison.transcribe(row.phones,tab["script"],tab["plan"])
        for name,(voice,amount,seed) in plans.items():
            engine.set_profile(voice)
            y,p = render_one(engine,s,pitch,variation=amount,seed=seed)
            metrics = comparison.measure(y,tab)
            del metrics["frames"]
            outputs[name].append(metrics)
            outputs[name+"_controls"].append(pre_vocoder(p,tab))
        print(row.name,"finished",round(time.perf_counter()-start,1),flush=True)
    result = aggregate(rows,tables,outputs)
    for v in result.values():
        for key,r in v.items():
            ref = base["original"][key]
            if r["total"]!=ref["total"] or abs(ref["actual"]-r["actual"])>1.e-6:
                raise ValueError("Reference panel drift")
    return dict(format="utvocal.svs.paired.v1",credit=paired.CREDIT,device=a.device,
                source=paired.ARCHIVE,reference=REFERENCE,model=sha256(a.model/artifact.MANIFEST),
                recipe=engine.metadata["recipe"]["name"],selection=engine.metadata["selection"],
                scripts={m.__name__:sha256(Path(m.__file__)) for m in
                         (runtime,paired,comparison,phrase_audio,contrast)},script=sha256(Path(__file__)),
                same_measured_pitch=True,automatic_pitch_test=False,independent_singers=1,
                seconds=time.perf_counter()-start,previous=base,current=result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tyc",type=Path,default=Path("data/tyc"))
    parser.add_argument("--archive",type=Path,default=Path("data/raw/tyc-study/unofficial.zip"))
    parser.add_argument("--baseline",type=Path,default=Path("outputs/initial/A/original-A.json"))
    parser.add_argument("--support",type=Path,default=Path("outputs/initial/A/paired-A.json"))
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--flow",action="store_true",help="Also score four fixed seeds at variation 0.25")
    args = parser.parse_args()
    if (args.out.exists() or args.out.suffix.lower()!=".json"
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.tyc,args.model))):
        parser.error("Write new local aggregate measurements outside the voicebank and model")
    result = run(args)
    score_commands.save_report(args.out,result)
    for name,group in result["current"].items():
        print(name,group["all"])
