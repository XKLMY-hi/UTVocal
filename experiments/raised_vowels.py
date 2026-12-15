"""Controlled high-note experiment on the development CV and VCV queries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.cv_audit import V,compare_index,classify,SAMPLES
from experiments.numeric_audit import descriptor,pitch_stats,REST
from experiments.sparse_carrier import SparseCarrier, projection
from experiments.worldline_reference import verify_panel
from utvocal import loose
from utvocal.dsp import SR
from utvocal.inference import load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import VOWELS,Note,Score
from utvocal.voicebank import resolve_entry


def cv(renderer,index):
    auto = loose.read(renderer.bank,index)
    timing = compare_index(renderer.report,auto)
    aliases = [r["alias"] for r in timing["cases"]]
    if not set(V).issubset(aliases):
        raise ValueError("Missing isolated templates")
    names = list(V)+[n for n in aliases if n not in V and VOWELS.get(n[-1]) in tuple("aiueo")]
    for alias in names:
        entry = resolve_entry(renderer.report,alias)
        yield dict(alias=alias,label="aiueo".index(VOWELS[alias[-1]]),midi=65,
                   sha256=auto["sample_hashes"][entry["wav"]],start=entry["start_sample"],
                   stop=entry["end_sample"],pre=round(entry["preutterance_ms"]*SR/1000))


def materialize(renderer,row,*,continuous):
    entry = resolve_entry(renderer.report,row["alias"])
    file = renderer.bank/entry["wav"]
    start,stop,pre = row["start"],row["stop"],row["pre"]
    if (sha256(file)!=row["sha256"] or (entry["start_sample"],entry["end_sample"])!=(start,stop)
            or round(entry["preutterance_ms"]*SR/1000)!=pre):
        raise ValueError("Changed source or timing")
    raw = load_audio(file,start=start,stop=stop,resampler=None if continuous else renderer.codec.resampler)
    anchor = REST+pre if continuous else 0
    length = len(raw)-pre if continuous else SAMPLES
    note = Note("?"+row["alias"],row["midi"],anchor,anchor+length)
    phrase = renderer.prepare(Score((note,),note.end+(REST if continuous else 0)),flat=True)
    if phrase.units[0].entry!=entry or phrase.lead+anchor!=(REST if continuous else 0)+pre:
        raise ValueError("Mismatched preutterance")
    return phrase,descriptor(raw[pre:])


def summarize(rows):
    results = {}
    for key in rows[0]["scores"]:
        scores = [row["scores"][key] for row in rows]
        counts = Counter()
        for arm in ("own","fixed"):
            counts[arm] = sum(row[arm]["hit"] for row in scores)
            counts[arm+"_margin"] = float(np.median([row[arm]["margin"] for row in scores]))
            if "/" in key:
                base = [row["scores"]["point/"+key.split("/")[1]] for row in rows]
                counts[arm+"_wins"] = sum(not a[arm]["hit"] and b[arm]["hit"] for a,b in zip(base,scores))
                counts[arm+"_losses"] = sum(a[arm]["hit"] and not b[arm]["hit"] for a,b in zip(base,scores))
        counts["drift_db"] = float(np.median([r["drift_db"] for r in scores]))
        counts["peak"] = max(r["peak"] for r in scores)
        counts["labels"] = dict(Counter("aiueo"[r["label"]] for r in rows if not r["scores"][key]["fixed"]["hit"]))
        if key!="raw":
            counts.update({k:sum(s["pitch"][k] for s in scores) for k in ("within_50","frames","octave_errors")})
        results[key] = dict(counts)
    return dict(total=len(rows),scores=results)


@torch.inference_mode()
def measure(renderer,rows,*,continuous,shifts,rules):
    model = renderer.codec.model
    refs = {}
    cases = []
    for i,row in enumerate(rows):
        phrase,orig = materialize(renderer,row,continuous=continuous)
        note = phrase.units[0].note
        label = row["label"]
        vectors = dict(raw=orig)
        scores = {"raw":dict(drift_db=0.,peak=0.)}
        for shift in shifts:
            hz = 440.*2**((note.midi+shift-69)/12)
            for rule in rules:
                model.carrier.rule = rule
                full = renderer.render(phrase,phrase.pitch+shift*100)
                y = full[phrase.lead+note.start:phrase.lead+note.end]
                if len(y)!=note.end-note.start or not np.isfinite(y).all():
                    raise ValueError("Invalid sample count or values")
                key = f"{rule}/{shift}"
                vec = descriptor(y)
                vectors[key] = vec
                scores[key] = dict(pitch=pitch_stats(track(y,max_hz=1200),hz),
                                   drift_db=float(np.mean(abs(vec-orig))),peak=float(abs(y).max()))
        renderer.sources.clear()
        if i<5:
            if label!=i:
                raise ValueError("Invalid reference order")
            for k,v in vectors.items():
                refs.setdefault(k,[]).append(v)
        else:
            for k,v in vectors.items():
                for arm,ref in (("own",k),("fixed","raw")):
                    scores[k][arm] = classify(np.asarray(refs[ref]),v,label)
            cases.append(dict(**row,scores=scores))
        if (i+1)%25==0:
            print(i+1,"processed",flush=True)
    if set(r["sha256"] for r in cases) & set(r["sha256"] for r in rows[:5]):
        raise ValueError("A query shares the template recording")
    return cases


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--cv",type=Path,required=True)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--bank",type=Path,default=Path("data/tyc"))
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rules",nargs="+",default=["point","peak","cap","support","power","half","full"])
    p.add_argument("--shifts",nargs="+",type=int,default=[12])
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    if (args.out.exists() or any(args.out.resolve().is_relative_to(d.resolve()) for d in (args.bank,args.cv))
            or "point" not in args.rules or args.threads < 1 or not all(-12<=x<=12 for x in args.shifts)):
        p.error("Use a fresh output, point control and shifts within an octave")
    torch.set_num_threads(args.threads)
    codec = V2Codec(args.checkpoint,args.device,retune_upper=True)
    codec.model.carrier = SparseCarrier(codec.model.carrier.anchored).to(codec.device).eval()
    panel = json.loads(args.panel.read_text(encoding="utf8"))
    if panel["panel"]!="ksnm":
        p.error("Use the development group only")
    options = dict(shifts=args.shifts,rules=args.rules)
    solo = PhraseRenderer(args.cv,codec)
    cases = dict(cv=measure(solo,list(cv(solo,args.index)),continuous=False,**options))
    continuous = PhraseRenderer(args.bank,codec)
    rows = list(verify_panel(panel))
    data = []
    for layer in dict.fromkeys(r["layer"] for r in rows):
        print(layer,flush=True)
        group = [r for r in rows if r["layer"]==layer]
        data.extend(measure(continuous,group,continuous=True,**options))
    cases["vcv"] = data
    report = dict(checkpoint=codec.checkpoint,device=args.device,torch=str(torch.__version__),
                  threads=torch.get_num_threads(),
                  script=sha256(Path(__file__)),carrier=sha256(Path(__file__).with_name("sparse_carrier.py")),
                  projection=sha256(Path(projection.__file__)),
                  panel=sha256(args.panel),index=sha256(args.index),options=options,
                  summary={key:summarize(rows) for key,rows in cases.items()},cases=cases)
    for key,table in report["summary"].items():
        for method,vals in table["scores"].items():
            print(key,method,vals["fixed"],vals["own"],round(vals["drift_db"],3),vals.get("within_50"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False,ensure_ascii=False)
