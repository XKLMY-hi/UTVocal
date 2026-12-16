"""Checks for the resident renderer and for a bounded pretraining rehearsal."""
from dataclasses import replace
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .. import analysis_v2 as ac, expression
from ..dsp import SR,HOP
from ..provenance import sha256
from ..score import read_ust
from . import artifact,config,fixture,storage,training
from .runtime import Engine


def cuda_probe(dev,precision):
    """Device discovery alone does not establish that the wheel can run kernels."""
    with torch.enable_grad():
        x = torch.linspace(-1.,1.,4096,device=dev).reshape(1,4,1024).requires_grad_()
        k = torch.ones((8,4,7),device=dev,requires_grad=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=precision=="bf16"):
            h = torch.nn.functional.conv1d(x,k,padding=3)
        z = torch.fft.rfft(h.float(),norm="ortho")
        energy = z.abs().square().mean()
        energy.backward()
        if (not torch.isfinite(x.grad).all() or not torch.isfinite(k.grad).all()
                or not 0.<float(energy)<10000.):
            raise FloatingPointError("CUDA convolution or FFT backward produced invalid values")
        return dict(convolution=str(h.dtype),fft=str(z.dtype),backward=True)


def system(device,precision,location):
    dev = torch.device(device)
    selected = training.precision(dev,precision)
    report = training.environment(dev)
    directory = Path(location).resolve()
    while not directory.exists():
        directory = directory.parent
    report.update(precision=selected,free_disk_gib=shutil.disk_usage(directory).free/2**30)
    if dev.type=="cuda":
        free,_ = torch.cuda.mem_get_info(dev)
        report.update(free_mib=free/2**20,native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                      wheel_architectures=torch.cuda.get_arch_list(),kernels=cuda_probe(dev,selected))
    return report


def recipe(name):
    return config.Recipe.load(training.ROOT/"recipes"/("svs_"+name+".json"))


def source_info(store):
    roles = {}
    for split in storage.ROLES:
        rows = [r for r in store.rows if r["split"]==split]
        scored = [r for r in rows if r["notes"]]
        roles[split] = dict(clips=len(rows),hours=sum(r["frames"] for r in rows)*HOP/SR/3600.,
                            scored=len(scored),score_minutes=sum(r["frames"] for r in scored)*HOP/SR/60.,
                            score_voices=sorted({r["voice"] for r in scored}))
    return dict(manifest=store.sha,source=store.meta["identities"],fixture=store.meta["fixture"],
                bytes=sum((store.path/name).stat().st_size for name in storage.FILES),splits=roles)


def record(y):
    x = y.astype(np.float64)
    return dict(samples=len(y),peak=float(abs(y).max()),rms=float(np.sqrt(np.mean(x*x))),
                full_scale=int(np.sum(abs(x)>=1.)))


def distribution(times):
    return dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),max=float(max(times)))


def benchmark(folder,*,device="cpu",profile=None,threads=1,rounds=7):
    """Measure warm end-to-end score latency. Do not read the data or a bank."""
    if type(rounds)!=int or rounds<1 or type(threads)!=int or threads<1:
        raise ValueError("Check timing rounds and thread count")
    path = training.ROOT/"examples"/"sora.ust"
    score = read_ust(path)
    expr = expression.Expression.load(path.with_suffix(".expression.json"),score,0)
    if score.samples!=5*SR:
        raise ValueError("Expected the fixed five-second test")
    torch.set_num_threads(threads)
    dev = torch.device(device)
    if dev.type=="cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    engine = Engine(folder,profile,device=device)
    training.sync(dev)
    load = time.perf_counter()-start
    times = []
    for i in range(rounds+1):
        t = time.perf_counter()
        state = engine.preview(score)
        ready = time.perf_counter()
        phrase = engine.prepare(score,state)
        y = engine.synthesize(phrase,expression=expr)
        end = time.perf_counter()
        if not i:
            cold = end-t
            first = y
        else:
            times.append((ready-t,end-ready,end-t))
    if len(y)!=score.samples or phrase.plan.lead!=0 or not np.isfinite(y).all() or np.std(y)<1.e-6:
        raise ValueError("Empty or truncated synthesis")
    preview,post,total = map(distribution,zip(*times))
    # A curve returned to the editor must skip the learned pitch model and
    # leave every non-pitch control unchanged on the same note grid.
    manual = dict(state,cents_from_A4=[x+100. for x in state["cents_from_A4"]])
    raised = engine.prepare(score,manual)
    keep = np.arange(ac.CHANNELS)!=ac.PITCH
    drift = float(abs(raised.controls[:,keep]-phrase.controls[:,keep]).max())
    offset = float(abs(raised.plan.pitch-phrase.plan.pitch-100.).max())
    neutral = engine.synthesize(phrase)
    changed = engine.synthesize(raised)
    axis = {}
    for name in expression.NAMES:
        fx = expression.Expression.compile(score,0,{name:.65})
        axis[name] = float(np.std(engine.synthesize(phrase,expression=fx)-neutral))
    pitch_effect = float(np.std(changed-neutral))
    repeat = float(abs(first-y).max())
    if (drift>1.e-5 or offset>1.e-3 or repeat>2.e-5 or pitch_effect<=1.e-6 or min(axis.values())<=1.e-7):
        raise ValueError("Repeated synthesis, independent F0 edit or expression routing failed")
    info = dict(format="utvocal.svs.check.v1",device=training.environment(dev),threads=threads,
                recipe=engine.metadata["recipe"]["name"],selection=engine.metadata["selection"],
                profile=sha256(profile) if profile else None,model=engine.proof["tuner"],
                rate=SR,hop=HOP,signal=record(y),timing_s=dict(load=load,first=cold,rounds=rounds,
                preview=preview,after_preview=post,complete=total),within_2s=total["p95"]<=2.,
                manual_pitch_max_error_cents=offset,other_controls_max_change=drift,
                repeated_sample_max_change=repeat,pitch_waveform_delta_std=pitch_effect,
                expression_waveform_delta_std=axis)
    if dev.type=="cuda":
        info["peak_mib"] = torch.cuda.max_memory_allocated(dev)/2**20
    return info


def brief(report):
    return json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)


def verify_shapes(trial,full):
    for key in ("generator","critics","acoustic"):
        if getattr(trial,key)!=getattr(full,key):
            raise ValueError("Rehearsal architecture no longer matches the target")
    for stage in artifact.STAGES:
        a,b = getattr(trial,stage),getattr(full,stage)
        if (a.batch,a.frames)!=(b.batch,b.frames) or a.steps>50:
            raise ValueError("Rehearsal must be bounded and use the full batch and duration")

def rehearse(out,*,data=None,full_size=False,device="cpu",micro=None,precision="fp32",threads=1,rounds=7):
    """Exercise both optimizer phases and a genuine save/load discontinuity.

    With no authorized data, build a synthetic fixture. Never start a long run.
    """
    out = Path(out)
    if data is not None and (not full_size or out.resolve().is_relative_to(Path(data).resolve())):
        raise ValueError("Use --full-size and a separate output for real training targets")
    trial = recipe("rehearsal" if full_size else "fixture")
    full = recipe("pretrain")
    if full_size:
        verify_shapes(trial,full)
    if micro is not None and (micro<=0 or any(getattr(trial,k).batch%micro for k in artifact.STAGES)):
        raise ValueError("The microbatch must divide the global batch")
    report = dict(format="utvocal.svs.rehearsal.v1",full_size=full_size,
                  system=system(device,precision,out),stages={})
    out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    if data is None:
        trial = replace(trial,name="fixture")
        data = out/"procedure"
        fixture.build(data)
    store = training.load_corpus(Path(data),trial)
    report.update(corpus=source_info(store),corpus_seconds=time.perf_counter()-start)
    print(brief(report),flush=True)
    for stage in artifact.STAGES:
        cfg = getattr(trial,stage)
        rows = []
        midpoint = cfg.steps//2
        for resume in (False,True):
            if device=="cuda":
                gc.collect()
                torch.cuda.empty_cache()
            part = training.train(stage=stage,store=store,recipe=trial,out=out/stage,device=device,
                                  micro=micro,precision_name=precision,threads=threads,log_every=3,
                                  stop_after=cfg.steps if resume else midpoint,resume=resume)
            rows.append(part)
        if rows[-1]["resumed_from"]!=midpoint or not part["complete"]:
            raise ValueError("Missing resume or incomplete trial")
        valid = part["history"]
        metrics = valid[-1]["throughput"]
        if stage=="wave" and not metrics["train"].get("critic_grad",0)>0.:
            raise ValueError("Discriminators have not taken a step")
        result = dict(model=part["model"],steps=part["step"],resumed=midpoint,best=part["best_step"],
                      validation=[r["valid"]["score"] for r in valid],last_interval=metrics)
        if device=="cuda":
            for key in ("peak_mib","reserved_mib"):
                result[key] = max(r[key] for r in rows)
        if full_size:
            # Includes post-warmup adversarial work for the waveform stage.
            result["projected_hours_without_io"] = metrics["mean_s"]*getattr(full,stage).steps/3600.
        report["stages"][stage] = result
        print(stage,brief(result),flush=True)
    dst = out/"inference"
    artifact.export(out/"wave",out/"score",dst)
    if device=="cuda":
        gc.collect()
        torch.cuda.empty_cache()
    report["renderer"] = benchmark(dst,device=device,threads=threads,rounds=rounds)
    report["seconds"] = time.perf_counter()-start
    training.atomic(out/"check.json",report)
    return report
