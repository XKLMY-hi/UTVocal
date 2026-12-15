"""Test CV timing, a filename-only fallback and the local host on identical requests."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from copy import copy
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.numeric_audit import descriptor,pitch_stats
from experiments.worldline_reference import bridge,render
from utvocal.dsp import SR
from utvocal.inference import load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note,Score,VOWELS
from utvocal.voicebank import resolve_entry


V = tuple("あいうえお")
SHIFTS = (-12,0,12)
SAMPLES = int(.4*SR)


def anchor(entry,rate):
    return entry["start_sample"]*1000/rate+entry["preutterance_ms"]


def compare_index(configured,estimate):
    # Prefer isolated vowels for the template. A second filename with the
    # same bytes must never count as an independent query or timing vote.
    rows,seen,duplicates = [],{},{}
    for entry in sorted(estimate["entries"],key=lambda r:(r["alias"] not in V,r["wav"])):
        alias,wav = entry["alias"],entry["wav"]
        ref = resolve_entry(configured,alias)
        rate = configured["audio"][wav]["sample_rate"]
        if ref["wav"]!=wav:
            raise ValueError("Mismatched label: "+alias)
        digest = estimate["sample_hashes"][wav]
        if digest in seen:
            duplicates[alias] = seen[digest]
            continue
        seen[digest] = alias
        scale = 1000./rate
        offset = (entry["start_sample"]-ref["start_sample"])*scale
        end = (entry["end_sample"]-ref["end_sample"])*scale
        fixed = offset+entry["consonant_ms"]-ref["consonant_ms"]
        rows.append(dict(alias=alias,offset=offset,anchor=anchor(entry,rate)-anchor(ref,rate),
                         fixed=fixed,end=end,source=estimate["sample_hashes"][wav]))
    if not rows or len(rows)!=len({r["source"] for r in rows}):
        raise ValueError("Use one label per independent waveform")
    summary = {}
    for field in ("offset","anchor","fixed","end"):
        x = np.array([r[field] for r in rows])
        a = abs(x)
        summary[field] = dict(median=float(np.median(a)),bias=float(np.median(x)),
                              p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),
                              maximum=float(a.max()),within_25=int((a<=25.05).sum()),n=len(x))
    return dict(cases=rows,summary=summary,duplicate_of=duplicates)


def no_timing(renderer):
    # Keep the exact same labels and file hashes. Remove all suggested timing.
    out = copy(renderer)
    out.sources = {}
    rows = []
    for e in renderer.report["entries"]:
        info = renderer.report["audio"][e["wav"]]
        rows.append(dict(e,start_sample=0,end_sample=info["samples"],offset_ms=0.,cutoff_ms=0.,
                         preutterance_ms=0.,consonant_ms=0.,overlap_ms=0.))
    out.report = dict(renderer.report,entries=rows)
    return out


def classify(refs,value,truth):
    distances = np.mean(abs(refs-value),axis=1)
    answer = int(np.argmin(distances))
    hit = bool(answer==truth and (distances==distances.min()).sum()==1)
    margin = float(np.delete(distances,truth).min()-distances[truth])
    return dict(hit=hit,label=answer,margin=margin)


def retrieve(rows):
    for key in rows[0]["scores"]:
        refs = np.asarray([row["vectors"][key] for row in rows[:5]])
        fixed = np.asarray([row["vectors"]["raw"] for row in rows[:5]])
        for row in rows[5:]:
            x = row["vectors"][key]
            score = row["scores"][key]
            score["own"] = classify(refs,x,row["truth"])
            score["fixed"] = classify(fixed,x,row["truth"])
            score["drift_db"] = float(np.mean(abs(row["vectors"]["raw"]-x)))
    for row in rows:
        del row["vectors"]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for k,v in row["scores"].items():
            groups[k].append(v)
    table = {}
    for k,group in groups.items():
        p = [v["pitch"] for v in group]
        table[k] = dict(n=len(group),frames=sum(v["frames"] for v in p),
                        hit=sum(v["within_50"] for v in p),octave=sum(v["octave_errors"] for v in p),
                        own=sum(v["own"]["hit"] for v in group),fixed=sum(v["fixed"]["hit"] for v in group),
                        drift_db=float(np.median([v["drift_db"] for v in group])),
                        peak=max(v["peak"] for v in group))
    return table


@torch.inference_mode()
def evaluate(codec,bank,index,host,midi):
    book = PhraseRenderer(bank,codec)
    auto = PhraseRenderer(bank,codec,sample_index=index)
    timing = compare_index(book.report,auto.report)
    engines = dict(book=book,loose=auto,uncut=no_timing(auto))
    aliases = [r["alias"] for r in timing["cases"]]
    select = list(V)+[n for n in aliases if n not in V and VOWELS.get(n[-1]) in tuple("aiueo")]
    if not set(V).issubset(aliases):
        raise ValueError("Missing one or more individual vowel clips")
    cases = []
    for i,alias in enumerate(select):
        entry = resolve_entry(book.report,alias)
        file = (bank/entry["wav"]).resolve()
        rate = book.report["audio"][entry["wav"]]["sample_rate"]
        if not file.is_relative_to(bank) or sha256(file)!=auto.report["sample_hashes"][entry["wav"]]:
            raise ValueError("WAV changed")
        audio = load_audio(file,start=entry["start_sample"],stop=entry["end_sample"],resampler=codec.resampler)
        pre = round(entry["preutterance_ms"]*SR/1000)
        vectors,scores = {},{}
        def store(name,y,target):
            if (name!="raw" and len(y)!=SAMPLES) or not np.isfinite(y).all():
                raise ValueError("Bad synthesis length or value")
            vectors[name] = descriptor(y)
            hz = 440*2**((target-69)/12)
            scores[name] = dict(pitch=pitch_stats(track(y,max_hz=1200),hz),peak=float(abs(y).max()))
        store("raw",audio[pre:],midi)
        score = Score((Note("?"+alias,midi,0,SAMPLES),),SAMPLES)
        for engine,renderer in engines.items():
            phrase = renderer.prepare(score,flat=True)
            for shift in SHIFTS:
                y = renderer.render(phrase,phrase.pitch+100*shift)
                store(f"{engine}/{shift}",y[phrase.lead:],midi+shift)
            renderer.sources.clear()
        if host:
            for shift in SHIFTS:
                y = render(host,file,entry,rate,midi+shift,SAMPLES+pre)
                store(f"worldline/{shift}",y[pre:],midi+shift)
        cases.append(dict(alias=alias,truth="aiueo".index(VOWELS[alias[-1]]),scores=scores,vectors=vectors))
        if (i+1)%15==0:
            print(i+1,"of",len(select),flush=True)
    retrieve(cases)
    return dict(timing=timing,templates=cases[:5],queries=cases[5:],
                excluded=[k for k in aliases if k not in select],summary=summarize(cases[5:]))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank",type=Path,required=True)
    ap.add_argument("--sample-index",type=Path,required=True)
    ap.add_argument("--midi",type=int,default=65)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    ap.add_argument("--probe",type=Path,default=Path("outputs/host/bin/HostProbe/release/HostProbe.dll"))
    ap.add_argument("--host",type=Path)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    if (args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve()) for p in
        (args.bank,args.host) if p) or not 53<=args.midi<=74):
        ap.error("Use a fresh report outside the bank and a central reference pitch")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint,args.device,retune_upper=True)
    with (bridge(args.probe,args.host) if args.host else nullcontext()) as host:
        result = evaluate(codec,args.bank.resolve(),args.sample_index,host,args.midi)
    result.update(checkpoint=codec.checkpoint,device=args.device,torch=str(torch.__version__),
                  index=sha256(args.sample_index),script=sha256(Path(__file__)),midi=args.midi,
                  samples=SAMPLES,retune_upper=True)
    if args.host:
        native = args.host/"runtimes"/"win-x64"/"native"/"worldline.dll"
        result.update(probe=sha256(args.probe),native=sha256(native),core=sha256(args.host/"OpenUtau.Core.dll"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False,ensure_ascii=False)
    for k,v in result["summary"].items():
        print(k,v)
