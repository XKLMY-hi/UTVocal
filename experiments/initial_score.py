"""Do predicted 48 kHz CVs carry their requested Japanese initials?

The score path only receives the five (or four) isolated vowel references.
No query recording, preutterance, spectrum, duration or recorded fundamental
can enter the synthesizer. Raw and traditional resynthesis have their own
independent reference study. Compare attributes on matching CV keys.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import carrier_split as split, initial_probe as ip, initial_reference as ir, joint_bank as jb
from utvocal import acoustic as am, performance as perf
from utvocal.articulation import from_score
from utvocal.dsp import HOP
from utvocal.joint import energy, render, sequence as seq, tract as tr
from utvocal.provenance import sha256


def fixed(voice,bank,score):
    """Equalize preutterance, note duration, pitch and spacing across all rows."""
    items = from_score(score)
    starts = np.asarray([n.start for n in items])
    times = np.column_stack((starts-16*HOP,starts))
    pitch = np.full(score.samples//HOP,(items[0].midi-69)*100.,np.float32)
    plan = am.design(items,times,score.samples,pitch=pitch)
    script = seq.proposed(items,times,score.samples)
    x = voice.prior.predict(script,bank,plan=plan)
    z = render.apply(x,script,bank,voice.anchor)
    return perf.Prediction(None,plan,z,*perf.segments(items,times))


def requests(voice,estimator,layer):
    if list(ip.ROWS) != list(jb.ROLES) or tuple(jb.ROLES.values()) != ip.KANA or tuple(ip.VOWELS) != tuple(tr.VOWELS):
        raise ValueError("Review kana row ordering")
    for vowel in tr.VOWELS:
        score = jb.request(layer.midi,vowel)
        state = voice.preview(score)
        for n in (4,5):
            refs = [r for r in layer.references if n == 5 or r.vowel != vowel]
            if len(refs) != n or {r.source for r in refs} & {r.source for r in layer.targets.values()}:
                raise ValueError("Overlap or invalid number of references")
            profile,_ = estimator.choose(refs,voice.proof["field"])
            if n == 4 and profile.coverage[tr.VOWELS.index(vowel)]:
                raise ValueError("Leaked requested vowel")
            voice.bank = profile.bank(voice)
            automatic = voice.prepare(score,state)
            flat = automatic.with_pitch(np.full_like(automatic.plan.pitch,(layer.midi-69)*100.))
            equal = fixed(voice,voice.bank,score)
            if (automatic.plan.lead or len(automatic.spans) != len(ip.ROWS)
                    or not np.array_equal(flat.plan.pitch,equal.plan.pitch)):
                raise ValueError("Mismatched CV timeline")
            edits = {"pcm/"+str(shift):jb.edit(automatic,shift) for shift in jb.SHIFTS}
            yield vowel,n,dict(**edits,flat=flat,equal=equal)


def analyze(meter,arms,codec,texture,upper,layer,vowel,n):
    pred = arms["pcm/0"]
    rows = [dict(layer=layer.key,vowel=vowel,role=k,n=n,midi=layer.midi,
                 duration=float((t-start)/HOP),source=layer.targets[k,vowel].source)
            for k,t,(start,_) in zip(ip.ROWS,pred.nuclei,pred.spans,strict=True)]
    clips = defaultdict(list)
    clips["control"] = ip.cut(pred.controls,pred.nuclei)
    for k,p in arms.items():
        if p.plan.lead:
            raise ValueError("Unexpected pre-roll")
        y = perf.synthesize(codec,p,kind=texture,upper=upper)
        clips[k] = [ir.waveform(y,anchor) for anchor in p.nuclei]
        if k == "pcm/0":
            # Later observation contains neither the attack nor its immediate transition.
            clips["late"] = [ir.waveform(y,anchor+44*HOP) for anchor in p.nuclei]
    ir.score(meter,clips,rows)
    return rows


def run(a):
    start = time.perf_counter()
    voice,estimator,codec,texture,upper = split.prepare(a)
    energy.configure(codec,"limit")
    groups = jb.collect(a.tyc,a.cv)
    meter = ip.Probe.read(a.probe,a.device)
    cases = []
    for layer in groups.values():
        records = []
        for v,n,arms in requests(voice,estimator,layer):
            records.extend(analyze(meter,arms,codec,texture,upper,layer,v,n))
        print(layer.key,{k:v["correct"] for k,v in ir.summary(records).items()},
              round(time.perf_counter()-start,1),flush=True)
        cases.extend(records)
    if (len(cases) != 990 or len({(r["n"],r["source"]) for r in cases}) != 990
            or len({r["source"] for r in cases}) != 495):
        raise ValueError("Incomplete CV series")
    proof = dict(script=sha256(Path(__file__)),
                 code={m.__name__:sha256(Path(m.__file__)) for m in (ir,ip,jb,split,energy,seq,perf,render)},
                 inputs={k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()})
    return dict(proof=proof,device=a.device,seconds=time.perf_counter()-start,
                summary={n:ir.summary([r for r in cases if r["n"]==n]) for n in (4,5)},cases=cases)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tyc","cv","probe","joint-model","field","timing","tuner","checkpoint",
              "code-model","upper-model","atlas","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    split.save(p.parse_args(),run,p)
