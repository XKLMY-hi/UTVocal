"""Local, aggregate-only Japanese bank evaluation. No training or saved voice profiles.

Five single vowels supply the full condition. Four deliberately omit the
written vowel of each query. Compare against disjoint CV recordings, changing
only pitch for the octave stress tests. Never export a source sample, a
profile, a synthesis, an embedding or a bank inventory to the report.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import time
from zipfile import ZipFile

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import joint_bank as jb,initial_probe as ip
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.joint.profile import Profile
from utvocal.provenance import sha256
from utvocal.svs import artifact,runtime


TETO = "1959236f0ac9afdc0896c8830d6d921015c06ae9ea39d3ed2e7685d282c3ca37"
CREDITS = {"tyc":"つくよみちゃんUTAU音源（CV.夢前黎）","chiaki":"Vocal: Chiaki（千亞紀 CHiAKi）",
           "teto":"重音テト UTAU 単独音 © 小山乃舞世 2008. Personal, local checks only."}


def local_cv(folder):
    archive = folder.parent/"TETO-tandoku-100619.zip"
    if sha256(archive)!=TETO:
        raise ValueError("Use only the specified UTAU single-note edition")
    with ZipFile(archive) as bank:
        permitted = {hashlib.sha256(bank.read(f)).hexdigest() for f in bank.namelist()
                     if "/重音テト単独音/" in f and f.lower().endswith(".wav")}
    layers = [next(jb.bt.layers(folder,"",{"":63},panel)) for panel in jb.bt.GROUPS]
    layer = replace(layers[0],key="Teto",targets={})
    for p in layers:
        if ([v.source for v in layer.references]!=[v.source for v in p.references] or
                set(layer.targets)&set(p.targets)):
            raise ValueError("Conflicting CV layers")
        layer.targets.update(p.targets)
    ids = [r.source for r in (*layer.references,*layer.targets.values()) if r]
    if len(set(ids))!=60 or set(ids)-permitted:
        raise ValueError("Expected 60 distinct, unaltered CV recordings")
    return layer


def sound(engine,prediction,ctx):
    y = engine.synthesize(prediction)
    if prediction.plan.lead or len(y)!=prediction.plan.samples:
        raise ValueError("Unexpected CV pre-roll")
    audio = y.reshape(-1,HOP)[ctx].reshape(len(ctx),-1)
    return jb.wave.analyze(audio,prediction.plan.pitch[ctx]),y


def support(engine,layer,omit):
    refs = [r for r in layer.references if r.vowel!=omit]
    if (len(refs)!=5-int(omit is not None)
            or {r.source for r in refs}&{r.source for r in layer.targets.values()}):
        raise ValueError("Query audio in support")
    bank = Profile.fit(engine.projection.field,engine.proof["field"],refs)
    if omit and bank.coverage[jb.VOWELS.index(omit)]:
        raise ValueError("Vowel was not entirely hidden")
    return bank


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    engine = runtime.Engine(a.model,device=a.device)
    probe = ip.Probe.read(a.probe,a.device)
    layers = jb.collect(a.tyc,a.cv)
    if a.teto:
        layers["Teto"] = local_cv(a.teto)
    styles = {k:v for k,v in layers.items() if v.midi==67}
    seen = set()
    for layer in layers.values():
        ids = {r.source for r in (*layer.references,*layer.targets.values())}
        if len(ids)!=60 or ids&seen:
            raise ValueError("Overlapping layers")
        seen.update(ids)
    if tuple(jb.ROLES)!=tuple(ip.ROWS):
        raise ValueError("Unknown row ordering")
    tic = time.perf_counter()
    panels = defaultdict(lambda:defaultdict(list))
    consonants = defaultdict(list)
    for label,layer in layers.items():
        group = {"CV":"chiaki","Teto":"teto"}.get(label,"tyc")
        for vowel in jb.VOWELS:
            sheet = jb.request(layer.midi,vowel)
            state = engine.preview(sheet)
            ctx = jb.window(sheet)
            for n,profile in (("full",support(engine,layer,None)),("omitted",support(engine,layer,vowel)),
                              ("generic",None)):
                engine.set_profile(profile)
                p = engine.prepare(sheet,state)
                if p.plan.lead or not np.array_equal(p.plan.pitch,state["cents_from_A4"]):
                    raise ValueError("Timing or automatic pitch changed after changing voice")
                for shift in ((0,) if profile is None else jb.SHIFTS):
                    result,audio = sound(engine,jb.edit(p,shift),ctx)
                    rec = jb.judge(result,layer,styles,vowel)
                    tag = n+"/"+str(shift)
                    for region in (group,"all"):
                        panels[region][tag].extend(rec)
                    if shift==0 and n=="full":
                        frames = ac.analyze(np.pad(audio,(0,-len(audio)%(4*HOP))),version=ac.REFINED)
                        logits = probe.classify(ip.features(ip.cut(frames,p.nuclei)))
                        consonants[group].append(logits.argmax(1))
        print("layers",sum(map(len,consonants.values()))//5,"s",round(time.perf_counter()-tic,2),flush=True)
    counts = {k:{arm:jb.report(rows) for arm,rows in group.items()} for k,group in panels.items()}
    labels = np.arange(len(ip.ROWS))
    onset = {k:ip.matrix(np.tile(labels,len(x)),np.concatenate(x)) for k,x in consonants.items()}
    for arm,r in counts["all"].items():
        if r["n"]!=55*len(layers):
            raise ValueError("Incomplete evaluation")
    return dict(format="utvocal.svs.bank_study.v1",script=sha256(Path(__file__)),
                protocol=sha256(Path(jb.__file__)),measurement=sha256(Path(jb.wave.__file__)),
                model=sha256(a.model/artifact.MANIFEST),classifier=sha256(a.probe),
                layers=len(layers),source_files=len(seen),credits={k:CREDITS[k] for k in onset},
                f0_windows_per_cv=8,onset=onset,groups=counts)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tyc",type=Path,default=Path("data/tyc"))
    p.add_argument("--cv",type=Path,default=Path("data/eval-chiaki/ChiakiCV_tandoku"))
    p.add_argument("--teto",type=Path,help="Optional personal UTAU-only test. No saved bank data or audio.")
    p.add_argument("--probe",type=Path,default=Path("outputs/initial/A/probe.pt"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or any(
            a.out.resolve().is_relative_to(z.resolve()) for z in (a.tyc,a.cv,a.model,a.teto) if z)):
        p.error("Use a fresh local report outside all model and voice folders")
    r = run(a)
    score_commands.save_report(a.out,r)
    for key,group in r["groups"].items():
        print(key,[(k,x["vowel"],x["n"],x["hits"]) for k,x in group.items()])
