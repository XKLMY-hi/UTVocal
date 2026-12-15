"""Change only the imported harmonic envelope, then test real recordings and sparse partials."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import bandwidth_probe, lem_probe
from experiments.fit_envelope import variants
from utvocal import analysis_v2 as ac
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


@torch.inference_mode()
def generate(codec, audio, cents=None):
    model = codec.model
    batches = [dict(variants(x,ac.analyze(x,version=codec.analysis),reduced=True)) for x in audio]
    params = {k:torch.tensor(np.stack([row[k] for row in batches]),device=codec.device)
              for k in batches[0]}
    p = params["linear"]
    x = torch.tensor(audio,device=codec.device)
    q = model.carrier.quadrature(model.carrier.analyze_phase(x,p))
    z = model.encode(x,p)
    noise = torch.randn((1,x.shape[1]), device=x.device,
                        generator=torch.Generator(device=x.device).manual_seed(421)).expand(len(x), -1)
    residual = model.residual(z,p,noise)
    target = p[...,ac.PITCH:ac.PITCH+1] if cents is None else torch.full_like(p[...,:1],float(cents))
    return {name:model.render(residual,v,target,q) for name,v in params.items()}


def lem(windows, codec):
    refs = np.stack([[np.median([lem_probe.descriptor(x) for x in windows["ref", c, v,
                      lem_probe.NOTES.index(lem_probe.TARGET)]],0) for v in range(5)] for c in range(3)])
    rows = []
    for c in range(3):
        for v in range(5):
            for i in range(6):
                x = np.stack([windows["query", c,v,j][i] for j in range(len(lem_probe.NOTES))])
                systems = generate(codec,x,-1200)
                scores = {k:lem_probe.score(w.cpu().numpy(),refs,c,v,k) for k,w in systems.items()}
                rows.append(dict(color=c,vowel=v,occurrence=i,systems=scores))
    summary = lem_probe.summarize(rows)
    for k,d in summary.items():
        print("matched A3",k,d["all"],d["pitch_sd_db"],flush=True)
    return dict(rows=rows, summary=summary)


@torch.inference_mode()
def matched(data,codec):
    rows = defaultdict(list)
    for info,offset,x in bandwidth_probe.excerpts(data,32,validation_only=True):
        if info["split"] != "valid" or info["mode"] != "auto":
            continue
        signals = generate(codec, x[None,:])
        stacked = torch.cat([torch.tensor(x,device=codec.device)[None],*signals.values()])
        mag = codec.model.spectrum(stacked).abs().flatten(1)
        sc = torch.linalg.vector_norm(mag[1:]-mag[0],dim=1)/torch.linalg.vector_norm(mag[0]).clamp_min(1e-10)
        relative = torch.linalg.vector_norm(stacked[1:]-stacked[0],dim=1)/torch.linalg.vector_norm(stacked[0])
        snr = -20*torch.log10(relative.clamp_min(1e-10))
        peak = stacked[1:].abs().amax(1)
        result = {k:dict(sc=float(a),snr=float(b),peak=float(c)) for k,a,b,c in zip(signals,sc,snr,peak)}
        name = info["family"].split("/")[0]
        rows[name].append(dict(family=info["family"],source=info["source_sha256"],start=offset,systems=result))
    summary = {}
    for k,samples in rows.items():
        arms = {}
        for label in samples[0]["systems"]:
            metrics = [r["systems"][label] for r in samples]
            arms[label] = dict(n=len(samples),sc=float(np.median([r["sc"] for r in metrics])),
                               snr=float(np.median([r["snr"] for r in metrics])),
                               over=sum(r["peak"]>1 for r in metrics),
                               better=sum(r["sc"]<s["systems"]["linear"]["sc"] for r,s in zip(metrics,samples)))
            print(k,label,arms[label],flush=True)
        summary[k] = arms
    return dict(rows=rows,summary=summary,corpus=sha256(data/"corpus.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--parquet",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a = p.parse_args()
    if a.out.exists() or not (a.data or a.parquet) or (a.data and a.out.resolve().is_relative_to(a.data.resolve())):
        p.error("Use a fresh file outside a dataset, and select one or two tests")
    torch.set_num_threads(2)
    codec = V2Codec(a.checkpoint,a.device)
    results = dict(checkpoint=codec.checkpoint,device=a.device,torch=str(torch.__version__),
                   numpy=np.__version__,resampler=codec.resampler)
    if a.data:
        results["native"] = matched(a.data,codec)
    if a.parquet:
        results["organic"] = lem(lem_probe.inputs(a.parquet,resampler=codec.resampler),codec)
        results["organic"]["parquet"] = lem_probe.SHA
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",encoding="utf8") as stream:
        json.dump(results,stream,indent=2,allow_nan=False)
