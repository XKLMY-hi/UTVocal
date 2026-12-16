"""Measure UTvTU's existing Worldline.Resample on a frozen UTAU vowel panel.

The host is read-only. Original recordings go directly into the installed host
routine. Its output stays in a pipe and is reduced immediately to measurements.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.check_pitch import track
from experiments.compare_vowels_v2 import GROUPS, SHIFTS, results, summarize
from experiments.numeric_audit import PROFILE, descriptor, pitch_stats
from utvocal.dsp import SR
from utvocal.inference import load_audio
from utvocal.provenance import sha256
from utvocal.resampling import to_48k
from utvocal.voicebank import resolve_entry, scan


HOST_SR = 44100
FIELDS = ("layer","midi","ctx","label","alias","sha256","start","stop","pre")


def verify_panel(doc):
    profile = json.loads(PROFILE.read_text(encoding="utf8"))
    groups = GROUPS[doc["panel"]]
    order = [(layer,midi,context,i,f"- {token}{layer}") for layer,midi in profile["layers_midi"].items()
             for context,tokens in groups.items() for i,token in enumerate(tokens)]
    rows = doc["templates"]+doc["cases"]
    indexed = {r["alias"]:{k:r[k] for k in FIELDS} for r in rows}
    if len(rows)!=len(order) or len(rows)!=len(indexed):
        raise ValueError("Missing or duplicated panel entries")
    for key in order:
        row = indexed[key[-1]]
        if tuple(row[k] for k in FIELDS[:5])!=key:
            raise ValueError("Unexpected template, vowel, or register")
        yield row


def render(host, file, entry, rate, tone, size):
    # Account for integer truncation of the requested length in 44.1 kHz space.
    samples = math.ceil(size*HOST_SR/SR)
    request = dict(File=str(file), Tone=tone, Offset=entry["start_sample"]*1000/rate,
                   Length=(entry["end_sample"]-entry["start_sample"])*1000/rate,
                   Consonant=entry["consonant_ms"], Preutter=entry["preutterance_ms"],
                   Overlap=entry["overlap_ms"], Required=(samples+.001)*1000/HOST_SR)
    host.stdin.write((json.dumps(request,allow_nan=False)+"\n").encode("utf8"))
    host.stdin.flush()
    header = host.stdout.read(4)
    if len(header)!=4 or struct.unpack("<i",header)[0]!=samples:
        raise ValueError("Unexpected length returned by the UTvTU reference")
    raw = host.stdout.read(4*samples)
    if len(raw)!=4*samples:
        raise EOFError("Truncated UTvTU output")
    signal = to_48k(np.frombuffer(raw,dtype="<f4"),HOST_SR)
    if len(signal)<size or len(signal)>size+2 or not np.isfinite(signal).all():
        raise ValueError("Unusable reference audio")
    return signal[:size]


@contextmanager
def bridge(probe,folder):
    if os.name!="nt" or not probe.is_file() or not (folder/"OpenUtau.Core.dll").is_file():
        raise ValueError("Use a compiled HostProbe and a trusted Windows x64 UTvTU build")
    env = dict(os.environ,DOTNET_CLI_TELEMETRY_OPTOUT="1",DOTNET_NOLOGO="1")
    with subprocess.Popen(["dotnet",str(probe.resolve()),str(folder.resolve())],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as host:
        try:
            yield host
        finally:
            host.stdin.close()
            try:
                status = host.wait(timeout=20)
            except subprocess.TimeoutExpired:
                host.kill()
                host.wait()
                raise
        if status:
            raise RuntimeError(f"Host reference returned {status}")


def measure(host,bank,doc,*,render_note=render,engine="worldline"):
    report = scan(bank)
    panel = list(verify_panel(doc))
    rows = []
    for suffix in dict.fromkeys(row["layer"] for row in panel):
        vectors = defaultdict(lambda:defaultdict(list))
        local = []
        for row in (r for r in panel if r["layer"]==suffix):
            entry = resolve_entry(report,row["alias"])
            path = (bank/entry["wav"]).resolve()
            if (not path.is_relative_to(bank) or sha256(path)!=row["sha256"]
                    or entry["start_sample"]!=row["start"] or entry["end_sample"]!=row["stop"]
                    or round(entry["preutterance_ms"]*SR/1000)!=row["pre"]):
                raise ValueError("Input or timing changed for "+row["alias"])
            rate = report["audio"][entry["wav"]]["sample_rate"]
            raw = load_audio(path,start=row["start"],stop=row["stop"])
            ctx = row["ctx"]
            vectors["raw"][ctx].append(descriptor(raw[row["pre"]:]))
            scores = {}
            for shift in SHIFTS:
                midi = row["midi"]+shift//100
                y = render_note(host,path,entry,rate,midi,len(raw))
                note = y[row["pre"]:]
                key = f"{engine}/{shift}"
                vectors[key][ctx].append(descriptor(note))
                scores[key] = dict(**pitch_stats(track(note,max_hz=1200),440*2**((midi-69)/12)),
                                   peak=float(np.max(np.abs(y))))
            if ctx!="V":
                local.append(dict(**row,rate=rate,pitch=scores,prediction={}))
        tables = {"raw":results(vectors["raw"]["V"],vectors["raw"])}
        for key,groups in vectors.items():
            if key!="raw":
                tables[key+"/own"] = results(groups["V"],groups)
                tables[key+"/raw"] = results(vectors["raw"]["V"],groups)
        for row in local:
            row["prediction"] = {k:v[row["ctx"]][row["label"]] for k,v in tables.items()}
        rows.extend(local)
        print(suffix,len(rows),flush=True)
    return rows


def pair(before,after,*,engine="worldline",label="utvtu"):
    if before["panel"]!=after["panel"] or before["templates"]!=after["templates"]:
        raise ValueError("Different voicebank panels")
    result = {}
    for original,current in zip(before["cases"],after["cases"],strict=True):
        x0,y0 = original["prediction"]["raw"], current["prediction"]["raw"]
        if (any(original[k]!=current[k] for k in FIELDS)
                or any(x0[k]!=y0[k] for k in ("hit","pred"))
                or not all(math.isclose(x0[k],y0[k],abs_tol=1e-6) for k in ("own_db","margin_db"))):
            raise ValueError("Recording, timing or raw reference changed")
    for shift in SHIFTS:
        a,b = f"{engine}/{shift}",f"v2/{shift}"
        old = [r["pitch"][a] for r in before["cases"]]
        new = [r["pitch"][b] for r in after["cases"]]
        if [r["frames"] for r in old]!=[r["frames"] for r in new]:
            raise ValueError("Pitch denominator mismatch")
        by_reference = {}
        for ref in ("own","raw"):
            x = np.array([r["prediction"][a+"/"+ref]["hit"] for r in before["cases"]])
            y = np.array([r["prediction"][b+"/"+ref]["hit"] for r in after["cases"]])
            by_reference[ref] = {label:int(x.sum()), "candidate":int(y.sum()), "units":len(x),
                                 "improved":int((~x&y).sum()), "regressed":int((x&~y).sum())}
        result[str(shift)] = {f"pitch_{label}":before["summary"]["pitch"][a],
                              "pitch_candidate":after["summary"]["pitch"][b], "vowels":by_reference}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",type=Path,default=Path("data/tyc"))
    parser.add_argument("--vowels",type=Path,required=True,help="Frozen compare_vowels_v2 report")
    parser.add_argument("--probe",type=Path,default=Path("outputs/host/bin/HostProbe/release/HostProbe.dll"))
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--host",type=Path,help="Trusted UTvTU build directory")
    src.add_argument("--previous",type=Path,help="Reuse the same measured host panel for a different candidate")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve()) for p in
                                (args.bank,args.host) if p):
        parser.error("Use an unused report file outside the voicebank and host")
    doc = json.loads(args.vowels.read_text(encoding="utf8"))
    if args.previous:
        output = json.loads(args.previous.read_text(encoding="utf8"))
    else:
        native = args.host/"runtimes"/"win-x64"/"native"/"worldline.dll"
        output = dict(engine="UTvTU Classic Worldline.Resample",panel=doc["panel"],templates=doc["templates"],
                      probe=sha256(args.probe),core=sha256(args.host/"OpenUtau.Core.dll"),native=sha256(native))
        with bridge(args.probe,args.host) as host:
            rows = measure(host,args.bank.resolve(),doc)
        output.update(cases=rows,summary=summarize(rows))
    output.update(candidate=doc["v2"],vowels_sha256=sha256(args.vowels),comparison=pair(output,doc))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(output,stream,indent=2,allow_nan=False,ensure_ascii=False)
    for shift,stats in output["comparison"].items():
        print(shift,stats["vowels"],stats["pitch_utvtu"]["within_50"],stats["pitch_candidate"]["within_50"])
