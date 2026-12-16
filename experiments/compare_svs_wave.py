"""Controlled vocoder ablations on a fixed subset of the public singing data.

Each recording is verified against the pinned manifest before use. The subset
is intentionally unsuitable for resuming or exporting the full pretraining run.
"""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.svs import checks,precision,storage,training as t,wave,wave_task


INDEX = "adbf9cfdff0da1de4fd5fc2534f2fcf5f767dc37ad93e62198a376d04af443f4"
FORMAT = "utvocal.svs.vocoder_study.v1"


def singing(data):
    source = t.load_corpus(data,checks.recipe("pretrain"),controls_only=True)
    if source.sha!=INDEX:
        raise ValueError("Use the pinned public manifest")
    rows = [r for r in source.rows if r["domain"] in ("nit","pjs","vocalset")]
    if len(rows)!=2788 or rows!=source.rows[:len(rows)]:
        raise ValueError("Wrong singing partition")
    n = rows[-1]["start"]+rows[-1]["frames"]
    path = data/storage.AUDIO
    if not path.exists():
        path = path.with_suffix(path.suffix+".part")
    if path.resolve(strict=True)!=data.resolve()/path.name or path.stat().st_size<n*HOP*4:
        raise ValueError("Missing singing recordings")
    samples = np.memmap(path,mode="r",dtype="<f4",shape=(n,HOP))
    for r in rows:
        x = samples[r["start"]:r["start"]+r["frames"]]
        if hashlib.sha256(x).hexdigest()!=r["pcm"]:
            raise ValueError("Incomplete or changed singing recording")
    return SimpleNamespace(features=source.features[:n],rows=rows,wave=samples)


@torch.inference_mode()
def acoustic(task):
    truth,est = [],[]
    for j,item in enumerate(task.panel):
        _,p = task.valid.batch([item],task.device)
        g = wave_task.generator(task.device,task.recipe.seed,0,j)
        y = task.average(p,p[...,ac.PITCH:ac.PITCH+1],*wave.random_sources(p,g,training=False))
        truth.append(p[0,8:-8].cpu().numpy())
        est.append(ac.analyze(y[0].cpu().numpy(),version=ac.REFINED)[8:-8])
    x,y = np.vstack(truth),np.vstack(est)
    on = (x[:,ac.LEVEL]>-1.)&(x[:,ac.STRENGTH]>.8)
    seen = on&(y[:,ac.LEVEL]>-1.)&(y[:,ac.STRENGTH]>.6)
    env = x[:,ac.ENV]-y[:,ac.ENV]
    level = abs(x[:,ac.LEVEL]-y[:,ac.LEVEL])
    err = abs(x[:,ac.PITCH]-y[:,ac.PITCH])
    db = 100./np.log(10.)
    return dict(voiced=int(on.sum()),detected=int(seen.sum()),within50=int((seen&(err<=50.)).sum()),
                octave=int((seen&(abs(err-1200.)<=50.)).sum()),
                level_db=float(level[on].mean()*db),
                envelope_db=float(abs(env-env.mean(1,keepdims=True))[on].mean()*db))


def run(a):
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve())
            or a.steps%500 or not 500<=a.steps<=8000):
        raise ValueError("Use a fresh bounded experiment directory")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    kind = t.precision(device,a.precision)
    recipe = checks.recipe("pretrain")
    if a.compact:
        recipe = replace(recipe,generator=wave.FilterConfig(width=256,depth=8))
    if a.spectral:
        recipe = replace(recipe,critic_start=recipe.wave.steps)
    t.seed(recipe.seed)
    store = singing(a.data)
    task = wave_task.WaveTask(store,recipe,device,kind,recipe.wave.batch)
    info = dict(format=FORMAT,data=INDEX,subset=storage.identities(store.rows),
                recipe=recipe.as_dict(),hardware=t.environment(device),precision=kind,
                training=t.fingerprint("wave"),study=sha256(Path(__file__)),history=[],
                model=task.info,steps=a.steps)
    print("Singing subset verified",len(store.rows),task.info,flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    retries = 0
    elapsed = []
    for i in range(a.steps+1):
        if i:
            tic = time.perf_counter()
            for attempt in range(9):
                t.seed(recipe.seed+i)
                try:
                    row = t.metrics(task.step(i))
                    break
                except precision.Retry:
                    if attempt>=8:
                        raise
                    retries += 1
            t.sync(device)
            elapsed.append(time.perf_counter()-tic)
            if i%250==0:
                print("training",i,round(row["spectral"],4),round(np.mean(elapsed[-240:]),4),flush=True)
        if i%500:
            continue
        valid = task.validate()
        response = acoustic(task)
        record = dict(step=i,elapsed_s=time.perf_counter()-start,retries=retries,
                      validation=valid,acoustics=response,scale=task.scaler.get_scale(),
                      median_ms=round(float(np.median(elapsed)*1000),3) if elapsed else None)
        info["history"].append(record)
        print("held",i,round(valid["score"],4),response,record["median_ms"],retries,flush=True)
        if i in (1500,a.steps):
            name = "probe-"+str(i)+".pt"
            t.atomic(a.out/name,dict(format=FORMAT,step=i,subset=info["subset"],generator=recipe.as_dict()["generator"],
                     weights=t.cpu_state(task.average.state_dict())),binary=True)
            record["file"] = dict(name=name,sha256=sha256(a.out/name))
        t.atomic(a.out/"report.json",info)
        elapsed = []


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=4500)
    p.add_argument("--precision",choices=("fp16","fp32"),default="fp16")
    p.add_argument("--compact",action="store_true")
    p.add_argument("--spectral",action="store_true")
    run(p.parse_args())
