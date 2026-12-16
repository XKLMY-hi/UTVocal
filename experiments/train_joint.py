"""Local joint acoustic pilot on NIT and PJS. Never read query audio or test scores at selection."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import aligned_cache, joint_examples as ex, joint_objective as jo
from utvocal import acoustic
from utvocal.dsp import HOP, SR
from utvocal.joint import acoustics as ja, sequence, tract
from utvocal.provenance import sha256


def signature(root, field):
    return dict(field=sha256(field), training=sha256(Path(__file__)),
                code={m.__name__:sha256(Path(m.__file__)) for m in
                      (ja, ex, jo, sequence, tract, acoustic, aligned_cache, ex.fd)},
                songs={s:dict(index=sha256(root/s/"index.json"), split=aligned_cache.module(s).SPLIT,
                              credit=aligned_cache.module(s).CREDIT) for s in ex.TRAIN})


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write(path, obj, *, weights=False):
    temp = path.with_suffix(path.suffix+".part")
    if weights:
        torch.save(obj, temp)
    else:
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def performance(device, seconds, windows, length):
    result = dict(steps=len(seconds), seconds=float(sum(seconds)), median_ms=float(np.median(seconds)*1000.),
                  p95_ms=float(np.percentile(seconds, 95)*1000.), crops_s=windows*len(seconds)/sum(seconds),
                  audio_s_per_s=windows*length*HOP/SR*len(seconds)/sum(seconds))
    if device.type == "cuda":
        result.update(max_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                      max_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
    return result


def schedule(step, steps, lr):
    return lr*min(1., step/min(200., steps*.20))*(.55+.45*math.cos(math.pi*step/steps))


def train(args):
    device = torch.device(args.device)
    out = args.out
    if (args.steps < 1 or args.interval < 1 or args.batch < 2 or args.seed < 0
            or not 0. < args.lr < .1 or args.threads < 1 or args.length < 32
            or out.resolve().is_relative_to(args.data.resolve())
            or out.resolve().is_relative_to(args.field.parent.resolve())):
        raise ValueError("Check schedule, crop, device and output location")
    proof = signature(args.data, args.field)
    architecture = dict(mode=args.mode, width=args.width, block_register=args.block_register)
    settings = {key:getattr(args, key) for key in ("seed", "steps", "batch", "length", "lr", "interval", "device")}
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train_rows, valid, support, full, table, counts, sources = ex.prepare(args.data, args.field)
    batches = jo.Batches(train_rows, support, table, args.length, args.seed)
    model = ja.Model(**architecture).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.025)
    validation = ja.Prior(model, table, None, device)
    first = 1
    history, best = [], float("inf")
    if args.resume:
        state = torch.load(out/"latest.pt", weights_only=True, map_location="cpu")
        if (state["proof"] != proof or state["settings"] != settings or state["architecture"] != architecture
                or not np.array_equal(state["table"].numpy(), table) or state["format"] != ja.FORMAT
                or state["step"] >= args.steps or state["best"] != sha256(out/"best.pt")):
            raise ValueError("Need the same data, code, training configuration and paired checkpoint")
        model.load_state_dict(state["network"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"], device)
        first = state["step"]+1
        history, best = state["history"], state["score"]
    else:
        out.mkdir(parents=True, exist_ok=False)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    info = dict(format=ja.FORMAT, architecture=architecture, settings=settings, proof=proof,
                field=sources, parameters=sum(p.numel() for p in model.parameters()), hardware=hardware,
                torch=str(torch.__version__), cuda=torch.version.cuda, precision="fp32",
                train_frames=len(batches.targets), train_songs=len(train_rows), valid_songs=len(valid),
                phone_counts=counts.tolist(), vocabulary=sequence.SYMBOLS, history=history,
                prepare_s=time.perf_counter()-started, resumed_from=first-1)
    print(hardware, architecture, info["parameters"], "params,", len(batches.targets), "frames,",
          round(info["prepare_s"], 2), "s prep", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    losses, times = [], []
    if first == 1:
        write(out/"config.json", info)
    for i in range(first, args.steps+1):
        sync(device)
        start = time.perf_counter()
        model.train()
        tokens, features, midi, color, target, weight = batches.take(i, args.batch, args.mode, device)
        opt.param_groups[0]["lr"] = schedule(i, args.steps, args.lr)
        opt.zero_grad(set_to_none=True)
        loss = jo.objective(model(tokens, features, midi, color), target, weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        sync(device)
        times.append(time.perf_counter()-start)
        if i in (1, 20, 100):
            print("step", i, "loss", round(losses[-1], 4), "median ms",
                  round(1.e3*float(np.median(times[-20:])), 2), flush=True)
        if i%args.interval and i != args.steps:
            continue
        speed = performance(device, times, args.batch, args.length)
        model.eval()
        t = time.perf_counter()
        metrics = jo.evaluate(validation, valid, full)
        sync(device)
        record = dict(step=i, loss=float(np.mean(losses)), valid_s=time.perf_counter()-t,
                      throughput=speed, elapsed_s=time.perf_counter()-started, **metrics)
        if device.type == "cuda":
            record.update(peak_including_validation_mib=torch.cuda.max_memory_allocated(device)/2**20)
        history.append(record)
        checkpoint = dict(format=ja.FORMAT, proof=proof, step=i, table=torch.from_numpy(table),
                          architecture=architecture, network=model.state_dict())
        if metrics["score"] < best:
            best = metrics["score"]
            write(out/"best.pt", checkpoint, weights=True)
        info.update(best_step=min(history, key=lambda x:x["score"])["step"], validation_score=best,
                    sha256=sha256(out/"best.pt"))
        rng_gpu = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        write(out/"latest.pt", dict(**checkpoint, optimizer=opt.state_dict(), settings=settings,
                                     history=history, score=best, best=info["sha256"],
                                     rng=torch.get_rng_state(), gpu_rng=rng_gpu), weights=True)
        write(out/"report.json", info)
        print("step", i, "loss", round(record["loss"], 4), "validation", round(metrics["score"], 5),
              {s:round(v["vowel_db"], 3) for s, v in metrics["by_singer"].items()},
              "ms", round(speed["median_ms"], 1), "MiB", round(speed.get("max_allocated_mib", 0)),
              "elapsed", round(record["elapsed_s"], 1), flush=True)
        losses.clear()
        times.clear()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
    if proof != signature(args.data, args.field):
        raise ValueError("Code or input changed while training")
    return info


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "field", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--mode", choices=ja.MODES, required=True)
    p.add_argument("--block-register", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=5701)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--interval", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=192)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--lr", type=float, default=.0014)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
