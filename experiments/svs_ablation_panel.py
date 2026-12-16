"""Local validation of isolated vocoder and score trials, without exporting them.

The 152 vowel panel is a development diagnostic, never a new held-out test.
All systems have identical supplied pitch. Never send its contents to a trainer.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


import numpy as np
import torch

from experiments import compare_svs_wave as study,paired_svs as panel,svs_phrasing as phr
from utvocal import score_commands
from utvocal.dsp import HOP
from utvocal.joint import acoustics as ja,render
from utvocal.provenance import sha256
from utvocal.svs import balance,runtime,storage,training,wave


def load_probe(path,device):
    report = json.loads((path.parent/"report.json").read_bytes())
    files = [e for e in report["history"] if e.get("file",{}).get("name")==path.name]
    if (len(files)!=1 or sha256(path)!=files[0]["file"]["sha256"]
            or report["study"]!=sha256(Path(study.__file__))
            or report["training"]!=training.fingerprint("wave")
            or report["data"]!=study.INDEX or report["format"]!=study.FORMAT):
        raise ValueError("The waveform trial or its inputs changed")
    x = torch.load(path,map_location="cpu",weights_only=True)
    if (x["subset"]!=report["subset"] or x["step"]!=files[0]["step"] or
            x["format"]!=study.FORMAT or x["generator"]!=report["recipe"]["generator"]):
        raise ValueError("Different generator or singing panel")
    model = wave.Generator(wave.FilterConfig(**x["generator"]))
    model.load_state_dict(x["weights"],strict=True)
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError("Invalid generator weights")
    return model.eval().requires_grad_(False).to(device),dict(
        file=files[0]["file"],subset=x["subset"],step=x["step"],generator=x["generator"],
        critic_start=report["recipe"]["critic_start"],precision=report["precision"])


class Trial(runtime.Engine):
    """Only for comparing unpaired checkpoints with the same public inputs."""
    def __init__(self,folder,device):
        self.device = torch.device(device)
        self.net,field,self.timing,self.table,self.info = phr.frontend(folder,device)
        if self.info["data"]!=study.INDEX:
            raise ValueError("Use the same Japanese training set")
        self.projection = ja.Projection(field)
        self.proof = dict(field=storage.digest(field.curve.tolist()),tuner=sha256(folder/"resume.pt"),
                          timing=storage.digest([self.timing.weights.tolist(),self.timing.medians.tolist()]))
        self.performance = self.breath = None
        self.tuner = runtime.RelativePitch(self.net.pitch,self.device)
        self.anchor = "mean100"
        self.balance = "none"
        self.set_profile()


def evaluate(a):
    torch.set_num_threads(2)
    start = time.perf_counter()
    previous,expected = panel.reference(a.baseline,a.support,a.archive)
    rows = panel.paired.read(a.archive)
    tables = panel.paired.analyze(rows)
    voices = {d.name if d.name!="score" else d.parent.name:Trial(d,a.device) for d in a.model}
    probes = {p.parent.name+"-"+p.stem.split("-")[-1]:load_probe(p,a.device) for p in a.probe}
    if (len(voices)!=len(a.model) or len(probes)!=len(a.probe)
            or len({v.proof["field"] for v in voices.values()})!=1
            or len({v.proof["timing"] for v in voices.values()})!=1
            or len({x["subset"] for _,x in probes.values()})!=1):
        raise ValueError("Non-unique trial names or non-comparable training partitions")
    ref = panel.profiles(next(iter(voices.values())),a.tyc,expected,{r.source for r in rows})["all"]
    values = defaultdict(list)
    pad = panel.comparison.PAD*HOP
    for name,v in voices.items():
        v.set_profile(ref)
        for anchor in a.anchor:
            v.anchor = anchor
            tag = name+"/"+anchor+"/"
            for row,tab in zip(rows,tables,strict=True):
                s,pitch,_ = panel.comparison.transcribe(row.phones,tab["script"],tab["plan"])
                settings = dict(v.preview(s),cents_from_A4=pitch.tolist())
                p = v.prepare(s,settings)
                if p.plan.lead or not np.array_equal(p.plan.pitch,pitch):
                    raise ValueError("Changed reference pitch")
                frames = p.controls[pad//HOP:-pad//HOP]
                values[tag+"control"].append(panel.pre_vocoder(frames,tab))
                for mode in a.balance:
                    rendered = replace(p,controls=balance.match(p.controls,mode))
                    for key,(model,_) in probes.items():
                        v.wave = model
                        x = v.synthesize(rendered)[pad:-pad]
                        r = panel.comparison.measure(x,tab)
                        del r["frames"]
                        values[tag+key+"/"+mode].append(r)
            print(tag,round(time.perf_counter()-start,1),flush=True)
    summary = panel.aggregate(rows,tables,values)
    return dict(format="utvocal.svs.ablations.v1",reference=panel.REFERENCE,credit=panel.paired.CREDIT,
                script=sha256(Path(__file__)),response=sha256(Path(balance.__file__)),
                shared_pitch=True,previous=previous,results=summary,
                wave={k:v for k,(_,v) in probes.items()},score={k:v.info for k,v in voices.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,path in dict(tyc="data/tyc",archive="data/raw/tyc-study/unofficial.zip",
                       baseline="outputs/initial/A/original-A.json",support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+k,type=Path,default=Path(path))
    p.add_argument("--probe",type=Path,action="append",required=True)
    p.add_argument("--model",type=Path,action="append",required=True)
    p.add_argument("--anchor",nargs="+",choices=render.MODES,default=["mean100"])
    p.add_argument("--balance",nargs="+",choices=balance.MODES,default=["none"])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or len(set(a.anchor))!=len(a.anchor)
            or len(set(a.balance))!=len(a.balance)
            or any(a.out.resolve().is_relative_to(p.resolve()) for p in (a.tyc,*a.model))):
        p.error("Use a new local aggregate report")
    z = evaluate(a)
    score_commands.save_report(a.out,z)
    for name,rows in z["results"].items():
        r = rows["all"]
        print(name,r["across"],r["within"],r["hit"],round(r["db"],3),round(r["motion_error"],3))
