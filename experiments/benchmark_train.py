"""Measure a real optimizer and validation step without opening a corpus or saving weights."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import platform
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal.analysis_v2 import analyze
from utvocal.dsp import SR
from utvocal.pretrain import objective, runner
from utvocal.pretrain.corpus import BLOCK
from utvocal.pretrain.materials import generate
from utvocal.v2 import EditableCodec


def examples(cfg):
    """Short fixtures cover voiced, inharmonic and noise paths, without reading user files."""
    waves, control = [], []
    length = cfg.blocks*BLOCK
    t = np.arange(length)/SR
    for i in range(min(8, cfg.batch)):
        mode = "auto"
        if i % 4 < 2:
            hz = (170+30*i)*2**(.05*np.sin(t*32)+.2*t)
            phase = np.cumsum(hz)*(2*np.pi/SR)
            signal = sum(.18*np.sin(k*phase)/k for k in range(1,20))
            signal += np.random.default_rng(141+i).normal(size=length)*.008
        else:
            signal = generate("bronze" if i%4 == 2 else "air", i, seconds=max(1, math.ceil(length/SR)))
            signal = signal[:length]
            mode = "material"
        x = signal.astype("float32")
        waves.append(x)
        control.append(analyze(x, mode, version=cfg.analysis))
    index = np.arange(cfg.batch)%len(waves)
    x = torch.from_numpy(np.stack(waves)[index])
    p = torch.from_numpy(np.stack(control)[index])
    return x, p


def benchmark(cfg, device, steps, warmup):
    if cfg.precision == "bf16" and (device.type != "cuda" or
                                    not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise ValueError("Native CUDA BF16 is unavailable. Use --fp32 for a separate FP32 estimate.")
    torch.manual_seed(cfg.seed)
    x, p = examples(cfg)
    model = EditableCodec(cfg.model).to(device)
    criterion = objective.Objective().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(.9,.98), weight_decay=.01)
    count = sum(t.numel() for t in model.parameters())
    device_info = {"device":str(device), "cpu":platform.processor(), "torch":str(torch.__version__),
                   "system":platform.system(), "threads":torch.get_num_threads(), "numpy":np.__version__}
    cuda = device.type == "cuda"
    if cuda:
        device_info.update(gpu=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device),
                           total_bytes=torch.cuda.get_device_properties(device).total_memory,
                           available_before=torch.cuda.mem_get_info(device)[0], cuda=torch.version.cuda)
        torch.cuda.reset_peak_memory_stats(device)
    print(count, "parameters", cfg.precision, device_info, flush=True)
    elapsed = []
    for i in range(1, steps+warmup+1):
        # Include CPU -> device movement and all microbatches. Exclude disk I/O.
        batch = [((i-1)*cfg.accumulate+j+1,x,p) for j in range(cfg.accumulate)]
        runner.synchronize(device)
        t0 = time.perf_counter()
        metrics = runner.train_step(model, opt, batch, device, criterion, cfg, i)
        runner.synchronize(device)
        if i > warmup:
            elapsed.append(time.perf_counter()-t0)
        if not all(math.isfinite(float(value)) for value in metrics.values()):
            raise ValueError("Nonfinite train metrics")
    train_max = torch.cuda.max_memory_allocated(device) if cuda else None
    model.eval()
    validation = []
    # Use the exact validation circuit including phase analysis and muted Z.
    with torch.inference_mode():
        for i in range(4):
            runner.synchronize(device)
            t0 = time.perf_counter()
            item = criterion.validation(model, x.to(device), p.to(device), 427+i, split_high=cfg.split_high)
            runner.synchronize(device)
            if i:
                validation.append(time.perf_counter()-t0)
    if not all(math.isfinite(float(value)) for value in item.values()):
        raise ValueError("Nonfinite validation metrics")
    accurate_mean = float(np.mean(elapsed))
    val_batches = 4*math.ceil(cfg.per_family/cfg.batch)
    validation_count = 1+math.ceil(cfg.steps/cfg.validation_every)
    val_s = float(np.mean(validation))*val_batches
    return dict(recipe=asdict(cfg), parameters=count, environment=device_info,
                update_s=elapsed, warmup_steps=warmup, median_s=float(np.median(elapsed)),
                p95_s=float(np.percentile(elapsed,95)), mean_s=accurate_mean,
                audio_s_per_s=cfg.seconds_per_step/accurate_mean,
                train_hours_no_io=accurate_mean*cfg.steps/3600, validation_s_upper_estimate=val_s,
                validation_hours_estimate=validation_count*val_s/3600,
                sampled_hours=cfg.seconds_per_step*cfg.steps/3600,
                train_peak_allocated=train_max,
                peak_allocated=torch.cuda.max_memory_allocated(device) if cuda else None,
                peak_reserved=torch.cuda.max_memory_reserved(device) if cuda else None,
                code=runner.fingerprint())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--fp32", action="store_true", help="Measure an FP32 variant, preserving the recipe file")
    parser.add_argument("--microbatch", type=int, help="Preserve examples per update using gradient accumulation")
    args = parser.parse_args()
    if args.out.exists() or min(args.threads,args.steps,args.warmup)<1:
        parser.error("Use a new report and positive counts")
    torch.set_num_threads(args.threads)
    requested = runner.Recipe.parse(json.loads(args.recipe.read_text(encoding="utf8")))
    cfg = replace(requested, precision="fp32") if args.fp32 else requested
    if args.microbatch is not None:
        effective = cfg.accumulate*cfg.batch
        if args.microbatch < 1 or effective % args.microbatch:
            parser.error("Microbatch must divide the requested effective batch")
        cfg = replace(cfg, batch=args.microbatch, accumulate=effective//args.microbatch)
    if args.steps+args.warmup > cfg.steps:
        parser.error("Use a benchmark no longer than the training schedule")
    result = benchmark(cfg, torch.device(args.device), args.steps, args.warmup)
    result.update(requested=asdict(requested), exact_recipe=cfg == requested)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print({key:value for key,value in result.items() if key not in
           ("recipe","requested","code","update_s","environment")})
