"""Fit a bounded upper harmonic power prior with a fixed schedule and no validation feedback."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from experiments import train_latent, upper_data
from utvocal import upper_prior as up
from utvocal.provenance import sha256


def fit(samples, config, options, device, *, report=None, interval=250):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.seed)
        model = up.Prior(config)
    model.normalize(samples)
    model.to(device)
    data = samples.to(device)
    draw = torch.Generator(device=device).manual_seed(options.seed+5)
    opt = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=.01)
    start = time.perf_counter()
    log, window = [], []
    for step in range(1, options.steps+1):
        batch = data.index_select(0, torch.randint(0, len(data), (options.batch,), generator=draw,
                                                   device=device))
        opt.param_groups[0]["lr"] = lr = options.rate(step)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        window.append(torch.stack((loss.detach(), norm.detach())))
        if step%interval == 0 or step == options.steps:
            objective, preclip = torch.stack(window).mean(0).tolist()
            if not math.isfinite(objective):
                raise ValueError("Non-finite upper loss")
            row = dict(step=step, lr=lr, loss=objective, preclip=preclip, seconds=time.perf_counter()-start)
            if report:
                report(row)
            log.append(row)
            window.clear()
    return model.eval(), log


def run(a):
    start = time.perf_counter()
    info, samples = upper_data.load(a.codes, a.labels, a.dry)
    config = up.Config(width=a.width, depth=a.depth)
    options = train_latent.Options(steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed, warmup=a.warmup)
    proof = dict(config=asdict(config), train=asdict(options), script=sha256(Path(__file__)),
                 model=sha256(Path(up.__file__)), schedule=sha256(Path(train_latent.__file__)),
                 labels=sha256(a.labels/"manifest.json"), codes=sha256(a.codes/"manifest.json"),
                 codec=info["codec"], families=info["families"], dry=a.dry, corpus=info["corpus"],
                 features=info["features"], device=a.device, torch=str(torch.__version__), credits=info["credits"])
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out/"run.json").open("x", encoding="utf8") as f:
        json.dump(proof, f, allow_nan=False, indent=2, ensure_ascii=False)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with (a.out/"history.jsonl").open("x", encoding="utf8") as f:
        def report(row):
            f.write(json.dumps(row, allow_nan=False)+"\n")
            f.flush()
            print(row["step"], round(row["loss"], 5), round(row["seconds"], 2), flush=True)
        model, log = fit(samples, config, options, a.device, report=report)
    dest = a.out/"upper.pt"
    model.save(dest, proof)
    result = dict(sha256=sha256(dest), parameters=sum(p.numel() for p in model.parameters()),
                  baseline=model.fraction.tolist(), elapsed_s=time.perf_counter()-start, last=log[-1],
                  gpu_bytes=torch.cuda.max_memory_allocated() if a.device == "cuda" else None)
    with (a.out/"summary.json").open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("codes", "labels", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for field, val in asdict(train_latent.Options(steps=3500, batch=32, seed=4279)).items():
        p.add_argument("--"+field, type=type(val), default=val)
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.codes, args.labels)):
        p.error("Use a new directory outside the inputs")
    torch.set_num_threads(1)
    print(run(args))
