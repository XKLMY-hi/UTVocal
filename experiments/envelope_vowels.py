"""Envelope-only changes on fixed real UTAU intervals, with a constant carrier and residual."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.compare_vowels_v2 import results, summarize, SHIFTS
from experiments.fit_envelope import variants
from experiments.target_envelope import FilteredCarrier
from experiments.numeric_audit import REST, descriptor, observe
from experiments.worldline_reference import verify_panel
from utvocal import analysis_v2 as ac
from utvocal.inference import load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score
from utvocal.voicebank import resolve_entry


@torch.inference_mode()
def run(renderer,source,*,target_filter=False):
    rows = list(verify_panel(source))
    if source["panel"]!="ksnm":
        raise ValueError("Use the development vowel panel")
    if target_filter:
        model = renderer.codec.model
        model.carrier = FilteredCarrier(model.carrier.anchored).to(renderer.codec.device).eval()
    all_cases = []
    for layer in dict.fromkeys(r["layer"] for r in rows):
        vectors = defaultdict(lambda:defaultdict(list))
        cases = []
        for item in (r for r in rows if r["layer"]==layer):
            entry = resolve_entry(renderer.report,item["alias"])
            path = renderer.bank/entry["wav"]
            if (sha256(path)!=item["sha256"] or entry["start_sample"]!=item["start"]
                    or entry["end_sample"]!=item["stop"]):
                raise ValueError("Source recording or input interval changed")
            raw = load_audio(path,start=item["start"],stop=item["stop"])
            x = load_audio(path,start=item["start"],stop=item["stop"],resampler=renderer.codec.resampler)
            pre = item["pre"]
            ctx = item["ctx"]
            midi = item["midi"]
            note = Note("?"+item["alias"],midi,REST+pre,REST+len(raw))
            phrase = renderer.prepare(Score((note,),note.end+REST),flat=True)
            if phrase.units[0].start != REST or phrase.lead or phrase.units[0].entry != entry or len(raw)!=len(x):
                raise ValueError("Mismatched UTAU timing")
            s = phrase.sources[0]
            controls = s.controls[0].cpu().numpy()
            ref = descriptor(raw[pre:])
            vectors["raw"][ctx].append(ref)
            pitch,drift = {},{}
            for name,adj in variants(x,controls,reduced=True):
                if target_filter and name not in ("linear","local_0.075"):
                    continue
                if (not np.array_equal(adj[:,:ac.ENV.start],controls[:,:ac.ENV.start])
                        or not np.array_equal(adj[:,ac.ENV.stop:],controls[:,ac.ENV.stop:])):
                    raise ValueError("Non-envelope parameters changed")
                source = replace(s,controls=torch.tensor(adj,device=s.controls.device)[None])
                current = replace(phrase,sources=(source,))
                rules = ["point"]
                if target_filter and name!="linear":
                    rules.extend(["log","amplitude","power","linear_mix"])
                for rule in rules:
                    if target_filter:
                        model.carrier.rule = rule
                    method = name if rule=="point" else name+"-"+rule
                    for shift in SHIFTS:
                        stats,y = observe(renderer,current,len(raw)-pre,midi,shift)
                        key = f"{method}/{shift}"
                        value = descriptor(y)
                        vectors[key][ctx].append(value)
                        pitch[key] = stats
                        drift[key] = float(abs(value-ref).mean())
            if ctx!="V":
                cases.append(dict(**item,pitch=pitch,drift_db=drift,prediction={}))
        tables = {"raw":results(vectors["raw"]["V"],vectors["raw"])}
        for key,groups in vectors.items():
            if key!="raw":
                tables[key+"/raw"] = results(vectors["raw"]["V"],groups)
                tables[key+"/own"] = results(groups["V"],groups)
        for row in cases:
            row["prediction"] = {k:v[row["ctx"]][row["label"]] for k,v in tables.items()}
        all_cases.extend(cases)
        renderer.sources.clear()
        print(layer,len(all_cases),flush=True)
    return all_cases


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,default=Path("data/tyc"))
    p.add_argument("--vowels",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--target-filter",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        p.error("Use a fresh report path outside the bank")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint,args.device)
    panel = json.loads(args.vowels.read_text(encoding="utf8"))
    rows = run(PhraseRenderer(args.bank,codec),panel,target_filter=args.target_filter)
    summary = summarize(rows)
    summary["drift_db"] = {key:float(np.median([row["drift_db"][key] for row in rows]))
                           for key in rows[0]["drift_db"]}
    for key,row in summary["retrieval"].items():
        print(key,row["correct"],row["count"],round(row["margin_db"],3))
    report = dict(checkpoint=codec.checkpoint,step=codec.step,device=args.device,torch=str(torch.__version__),
                  numpy=np.__version__,panel_sha256=sha256(args.vowels),summary=summary,cases=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(report,stream,allow_nan=False,ensure_ascii=False,indent=2)
