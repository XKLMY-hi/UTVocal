"""Repeat the paired effort diagnostic with fixed wider pitch meters."""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import calibrate_effort as cal, pitch_range as pr
from utvocal.provenance import sha256


ew = cal.ew
ac = ew.ac


@torch.inference_mode()
def windows(c,raw,model,decoder,arm,shift):
    codec,texture,upper = decoder
    p = raw.reshape(-1,3*ew.WINDOW,ac.CHANNELS)
    x = ew.contrast(model,p,c.note,c.vowel,c.direction,arm)
    pitch = p[...,ac.PITCH]+shift
    mid = ew.trial.MID
    start = mid*pr.HOP-pr.meter.SIZE//2
    audio = []
    for i in range(0,len(x),ew.BATCH):
        seed = ew.SEED+i
        t = torch.as_tensor(x[i:i+ew.BATCH],device=codec.device,dtype=torch.float32)
        f = torch.as_tensor(pitch[i:i+ew.BATCH],device=codec.device,dtype=torch.float32)[...,None]
        spec = ew.perf.residual(codec,t,texture,seed)
        spec = upper.apply(codec,t,spec,f)
        y = codec.render(spec,t,f,None,None,seed)
        audio.append(y[:,start:start+pr.meter.SIZE].cpu().numpy())
    return np.vstack(audio),pitch[:,mid-1:mid+1].mean(1)


def run(a):
    first = cal.initial(a)
    report = json.loads(a.report.read_text(encoding="utf8"))
    validation = json.loads(a.valid.read_text(encoding="utf8"))
    model = ew.checked(a.model)
    pairs,source = ew.ep.read(a.measurements,a.data,"test")
    if (report["source"]!=source or report["proof"]!=validation["proof"]
            or report["proof"]["first"]!=sha256(a.first) or report["proof"]["script"]!=sha256(Path(cal.__file__))
            or report["valid"]!=sha256(a.valid) or report["choice"]!=ew.choose(validation["reports"])
            or validation["source"]!=first["source"] or validation["valid"] is not None):
        raise ValueError("Mismatched validation and test recipe")
    cases = ew.Cases.from_pairs(pairs)
    frames = ew.ep.controls(a.measurements,a.data,a.features,pairs)
    decoder = ew.trial.models(a)
    summary = {}
    for shift in ew.SHIFTS:
        for name in ("base",report["choice"]["arm"]):
            kind,m = cal.variant(model,name)
            x,target = windows(cases,frames,m,decoder,kind,shift)
            old = report["reports"][str(shift)][name]["all"]["counts"]
            n = old["pitch"]["n"]
            totals = n,old["pitch"]["value"],old["octave"]["value"],n-old["missed"]["value"]
            desc = pr.readings(x,target,totals)
            summary[f"{name}/{shift}"] = desc
            print(shift,name,desc["total"],flush=True)
    return dict(summary=summary,report=sha256(a.report),script=sha256(Path(__file__)),
                meter=sha256(Path(pr.meter.__file__)),experiment=sha256(Path(pr.__file__)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","data","measurements","features","checkpoint","code-model","upper-model","first",
              "valid","report","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.features,a.data))):
        p.error("Save a fresh JSON outside the corpus")
    torch.set_num_threads(1)
    start = time.perf_counter()
    doc = dict(run(a),seconds=time.perf_counter()-start)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,allow_nan=False)
