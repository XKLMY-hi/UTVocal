"""Measure the 11-row onset diagnostic on the same raw, UTAU and V2 units.

Local evaluation only. Audio is discarded after computing scores. Only the
pinned original executable runs, in scratch folders with one recording each.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import initial_probe as ip, original_reference as classic
from experiments.compare_vowels_v2 import PROFILE, REST, SHIFTS
from utvocal import analysis_v2 as ac, resampling
from utvocal.dsp import SR,HOP
from utvocal.inference import load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note,Score
from utvocal.voicebank import resolve_entry


def waveform(samples, anchor):
    """Identical 400 ms clip around the anchor. Absent context is silence."""
    if (samples.ndim != 1 or not np.isfinite(samples).all() or not 0 <= anchor < len(samples)
            or len(samples)-anchor < 20*HOP):
        raise ValueError("Inadequate onset waveform")
    size = 40*HOP
    start,end = max(0,anchor-size),min(len(samples),anchor+size)
    x = np.zeros(size*2,dtype=np.float32)
    x[start+size-anchor:end+size-anchor] = samples[start:end]
    x *= min(10.,.80/max(.0001,float(abs(x).max())))
    return ip.cut(ac.analyze(x,version=ac.REFINED),[size])[0]


def score(meter, clips, rows):
    arms = defaultdict(list)
    for key,x in clips.items():
        if len(x) != len(rows):
            raise ValueError("One complete treatment per file required")
        arms[key] = meter.classify(ip.features(np.stack(x)))
    timing = meter.timing([r["duration"] for r in rows])
    for i,r in enumerate(rows):
        r["pred"] = {"duration":ip.ROWS[timing[i]]}
        r["margin"] = {}
        for key,values in arms.items():
            z = values[i]
            truth = ip.ROWS.index(r["role"])
            r["pred"][key] = ip.ROWS[z.argmax()]
            r["margin"][key] = float(z[truth]-np.delete(z,truth).max())


def summary(rows):
    y = [ip.ROWS.index(r["role"]) for r in rows]
    return {k:ip.matrix(y,[ip.ROWS.index(r["pred"][k]) for r in rows]) for k in rows[0]["pred"]}


def query(bank, engine, key, midi):
    rows = []
    suffix = "" if key == "CV" else key
    for role,labels in zip(ip.ROWS,ip.KANA,strict=True):
        for v,kana in zip(ip.VOWELS,labels,strict=True):
            alias = ("- " if suffix else "")+kana+suffix
            e = resolve_entry(engine.report,alias)
            path = (bank/e["wav"]).resolve()
            if (not path.is_relative_to(bank.resolve())
                    or engine.report["audio"][e["wav"]]["sample_rate"] != classic.RATE):
                raise ValueError("Expected an in-bank 44.1 kHz mono clip")
            pre = round(e["preutterance_ms"]*SR/1000)
            row = dict(layer=key,role=role,vowel=v,source=sha256(path),duration=pre/HOP,midi=midi)
            rows.append((row,e,path,pre))
    return rows


def layer(records, engine, original, meter):
    clips = defaultdict(list)
    rows = []
    for row,e,path,pre in records:
        midi = row["midi"]
        raw = load_audio(path,start=e["start_sample"],stop=e["end_sample"],resampler=resampling.VERSION)
        clips["raw"].append(waveform(raw,pre))
        note = Note("?"+e["alias"],midi,REST+pre,REST+len(raw))
        phrase = engine.prepare(Score((note,),note.end+REST),flat=True)
        if phrase.lead or phrase.units[0].start != REST or phrase.units[0].entry != e:
            raise ValueError("Different source or timeline")
        for shift in SHIFTS:
            audio = original.render(path,e,classic.RATE,midi+shift//100,len(raw))
            y = engine.render(phrase,phrase.pitch+shift)[REST:REST+len(raw)]
            if len(y) != len(audio):
                raise ValueError("Different audio clock")
            clips[f"original/{shift}"].append(waveform(audio,pre))
            clips[f"codec/{shift}"].append(waveform(y,pre))
        rows.append(row)
    score(meter,clips,rows)
    return rows


def run(a):
    tic = time.perf_counter()
    meter = ip.Probe.read(a.probe,a.device)
    codec = V2Codec(a.checkpoint,a.device)
    mapping = json.loads(PROFILE.read_text(encoding="utf8"))["layers_midi"]
    roots = (a.tyc.resolve(),a.cv.resolve(),a.engine.resolve().parent)
    out,seen = [],set()
    for bank,keys in ((a.cv,{"CV":65}),(a.tyc,mapping)):
        engine = PhraseRenderer(bank,codec)
        for key,midi in keys.items():
            panel = query(bank,engine,key,midi)
            source = {r["source"] for r,*_ in panel}
            if len(source) != 55 or seen & source:
                raise ValueError("Duplicate CV recording")
            seen.update(source)
            with TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                if any(root.is_relative_to(path) for path in roots):
                    raise ValueError("Move scratch outside inputs")
                host = classic.Classic(a.engine,root,source)
                records = layer(panel,engine,host,meter)
                if len(host.runs) != 165 or len(host.copies) != 55:
                    raise ValueError("Inconsistent engine coverage")
            print(key,len(records),{k:v["correct"] for k,v in summary(records).items()},
                  round(time.perf_counter()-tic,1),flush=True)
            out.extend(records)
    if len(out) != 495 or len(seen) != 495:
        raise ValueError("Expected nine complete CV layers")
    return dict(script=sha256(Path(__file__)),engine=classic.ORIGINAL,probe=sha256(a.probe),
                checkpoint=codec.checkpoint,device=a.device,
                code={m.__name__:sha256(Path(m.__file__)) for m in (ip,classic,ac,resampling)},
                summary=summary(out),cases=out,seconds=time.perf_counter()-tic)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tyc","cv","probe","checkpoint","engine","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or any(args.out.resolve().is_relative_to(x.resolve()) for x in (args.tyc,args.cv,args.engine.parent))):
        p.error("Choose a fresh report outside banks and the original engine")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
