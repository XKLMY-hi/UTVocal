"""Do the chosen temporal coefficients transfer to actual unit synthesis?"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
import zipfile

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import paired_motion as pm, paired_original as po, paired_voice as pv
from experiments import recover_motion as trial, short_motion as sm
from utvocal import phrase
from utvocal.joint import recovery, deblur
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def summarize(rows,tables,items,old,portion):
    result = {}
    labels = np.concatenate([t["labels"] for t in tables])
    groups = np.concatenate([np.repeat(r.song,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    masks = dict(both=np.ones(len(labels),bool),**{k:groups==k for k in pv.TAKES})
    for name,values in items.items():
        r = {}
        hit = labels==np.concatenate([v["pred"] for v in values])
        pitch = np.concatenate([v["cents"] for v in values])
        desc = [x for row,t,y in zip(rows,tables,values,strict=True)
                for x in (sm.measures(y["frames"][i:j],row.frames[i:j]) for _,i,j in t["windows"])]
        for k,m in masks.items():
            stats = sm.summarize([x for i,x in enumerate(desc) if m[i]])
            if name in ("unit","codec"):
                prior = old["summary"][k][name]["mean"]
                if any(abs(prior[j]-stats["mean"][j])>.0005 for j in ("d10","db","step_error","direction")):
                    raise ValueError("Did not reproduce matched baseline")
            r[k] = dict(n=int(m.sum()),hit=int(hit[m].sum()),pitch_hit=int((pitch[m]<=50).sum()),**stats["mean"])
        result[name] = r
    if result["unit"]["both"]["hit"]!=portion["across"] or result["unit"]["both"]["pitch_hit"]!=portion["hit"]:
        raise ValueError("Unit vowel decisions or pitch changed")
    return result


def run(a):
    start = time.perf_counter()
    files = {k:sha256(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()}
    old,earlier,valid = [json.loads(x.read_text(encoding="utf8")) for x in (a.prior,a.original,a.valid)]
    if (old["script"]!=sha256(Path(pm.__file__)) or old["device"]!=a.device
            or any(old["inputs"][k]!=files[k] for k in ("archive","checkpoint"))
            or old["inputs"]["prior"]!=files["original"] or earlier["script"]!=sha256(Path(po.__file__))
            or valid["split"]!="valid" or valid["proof"]["inputs"]["checkpoint"]!=files["checkpoint"]
            or valid["proof"]["script"]!=sha256(Path(trial.__file__))
            or valid["proof"]["code"][deblur.__name__]!=sha256(Path(deblur.__file__))
            or trial.criteria(valid["reports"])[1]!="double" or trial.MODELS["double"]!=(2.,4.)):
        raise ValueError("Use the fixed study, device and temporal validation decision")
    rows = pv.read(a.archive)
    tables = pv.analyze(rows)
    renderer = phrase.PhraseRenderer(a.tyc,V2Codec(a.checkpoint,a.device,retune_upper=True))
    ordinary = V2Codec(a.checkpoint,a.device)
    enhanced = V2Codec(a.checkpoint,a.device)
    recovery.enable(enhanced)
    improved = V2Codec(a.checkpoint,a.device,retune_upper=True)
    recovery.enable(improved)
    update = phrase.PhraseRenderer(a.tyc,improved)
    items = defaultdict(list)
    with zipfile.ZipFile(a.archive) as z:
        for row,tab,counts in zip(rows,tables,earlier["counts"],strict=True):
            y = pm.waveform(z,row)
            packet = ordinary.encode(y)
            items["codec"].append(po.measure(ordinary.decode(packet),tab))
            items["codec_new"].append(po.measure(enhanced.decode(packet),tab))
            score,pitch,_ = po.transcribe(row.phones,tab["script"],tab["plan"])
            plan = renderer.prepare(score,flat=True)
            if [sha256(a.tyc/u.entry["wav"]) for u in plan.units]!=counts["sources"]:
                raise ValueError("Recorded units changed")
            trim = po.PAD*po.HOP
            for key,engine in (("unit",renderer),("unit_new",update)):
                x = engine.render(plan,pitch)
                items[key].append(po.measure(x[trim:-trim],tab))
            print(row.name,round(time.perf_counter()-start,1),flush=True)
    result = summarize(rows,tables,items,old,earlier["summary"]["unit"]["all"])
    return dict(credit=pv.CREDIT,summary=result,inputs=files,script=sha256(Path(__file__)),
                helpers={m.__name__:sha256(Path(m.__file__)) for m in (po,pv,pm,trial,sm,recovery,deblur)},
                seconds=time.perf_counter()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tyc","archive","prior","original","checkpoint","valid","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc,a.archive.parent))):
        p.error("Write a new report outside all source directories")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
