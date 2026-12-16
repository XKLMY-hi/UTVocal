"""Match isolated and vowel-linked CVs within the very same UTAU recording.

Read the two OTO entries independently. An identical kana or suffix alone
does not imply a paired observation. Do not use these files to fit a probe.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import initial_probe as ip, initial_reference as ir
from utvocal import analysis_v2 as ac, resampling
from utvocal.dsp import SR,HOP
from utvocal.inference import load_audio
from utvocal.provenance import sha256
from utvocal.voicebank import resolve_entry,scan


def repeated(first, other, rate):
    """Accept the same file and next repetition at the expected recording tempo."""
    if first["wav"]!=other["wav"]:
        return None
    offset = (other["start_sample"]-first["start_sample"])*1000/rate
    delta = offset+other["preutterance_ms"]-first["preutterance_ms"]
    if not 350 <= delta <= 650:
        raise ValueError("Expected the next CV, not a later repeat")
    return delta


def entry(path,e):
    y = load_audio(path,start=e["start_sample"],stop=e["end_sample"],resampler=resampling.VERSION)
    return y,round(e["preutterance_ms"]*SR/1000)


def panel(raw,first,linked,second):
    """Paired contexts and two duration controls in the original time frame."""
    if min(first,second)<0 or first>=second or second>=len(linked):
        raise ValueError("Expected extra input before the VCV anchor")
    return {"first":(raw,first),"second":(linked,second),
            "matched":(linked[second-first:],first),
            "first80":(raw[max(0,first-16*HOP):],min(first,16*HOP)),
            "second80":(linked[max(0,second-16*HOP):],min(second,16*HOP))}


def observation(samples,anchor):
    """Keep center and level fixed when shifting the classifier by up to 30 ms."""
    size = 40*HOP
    if not 0<=anchor<=len(samples)-size:
        raise ValueError("Missing vowel context")
    x = np.zeros(2*size,np.float32)
    n = min(size,anchor)
    x[size-n:] = samples[anchor-n:anchor+size]
    x *= min(10.,.8/max(.0001,float(abs(x).max())))
    return ac.analyze(x,version=ac.REFINED)


def summarize(meter,clips,rows):
    padded = {}
    for key,parts in clips.items():
        a = np.stack(parts)
        shifts = (-6,-3,0,3,6) if key in ("first","second") else (0,)
        for j in shifts:
            padded[key+(f"{j*5:+d}" if j else "")] = a[:,40+ip.OFFSETS+j]
    ir.score(meter,padded,rows)
    return ir.summary(rows)


def run(a):
    tic = time.perf_counter()
    ref = json.loads(a.reference.read_text(encoding="utf8"))
    if ref["script"]!=sha256(Path(ir.__file__)) or ref["probe"]!=sha256(a.probe):
        raise ValueError("Use the verified raw reference and its classifier")
    raw = {r["source"]:r for r in ref["cases"] if r["layer"]!="CV"}
    if len(raw)!=440:
        raise ValueError("Expected 440 distinct recordings")
    mapping = json.loads(ir.PROFILE.read_text(encoding="utf8"))["layers_midi"]
    engine = SimpleNamespace(report=scan(a.tyc))
    meter = ip.Probe.read(a.probe,a.device)
    cases,excluded,seen = [],Counter(),set()
    for layer,midi in mapping.items():
        clips = defaultdict(list)
        rows = []
        for row,e,path,pre in ir.query(a.tyc,engine,layer,midi):
            source = row["source"]
            if source in seen or any(row[k]!=raw[source][k] for k in row):
                raise ValueError("A different source or OTO entry was used")
            seen.add(source)
            alias = row["vowel"]+e["alias"][1:]
            other = resolve_entry(engine.report,alias)
            delta = repeated(e,other,ir.classic.RATE)
            if delta is None:
                excluded[layer] += 1
                continue
            for key,pair in panel(*entry(path,e),*entry(path,other)).items():
                clips[key].append(observation(*pair))
            rows.append(dict(**row,spacing_ms=delta))
        scores = summarize(meter,clips,rows)
        if any(r["pred"]["first"]!=raw[r["source"]]["pred"]["raw"] for r in rows):
            raise ValueError("Failed to reproduce same-file isolated baseline")
        cases.extend(rows)
        print(layer,len(rows),scores["first"]["correct"],scores["second"]["correct"],
              round(time.perf_counter()-tic,1),flush=True)
    if seen!=set(raw) or len(cases)+sum(excluded.values())!=440:
        raise ValueError("Incomplete panel")
    return dict(script=sha256(Path(__file__)),probe=sha256(a.probe),reference=sha256(a.reference),
                cases=cases,excluded=excluded,device=a.device,summary=ir.summary(cases),
                seconds=time.perf_counter()-tic)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tyc","probe","reference","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".json" or a.out.resolve().is_relative_to(a.tyc.resolve()):
        p.error("Use a fresh report outside the voicebank")
    torch.set_num_threads(1)
    report = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False,ensure_ascii=False)
