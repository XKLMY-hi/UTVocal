"""Single-device V2 pretraining with deterministic crops, validation and atomic resume."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .. import analysis_v2, bandwidth, dsp, harmonics, periodicity, provenance, resampling, v2
from ..provenance import sha256
from . import corpus, features, materials, nitech, objective, sampling


TRAIN_FORMAT = "utvocal.pretrain.v2"


@dataclass(frozen=True)
class Recipe:
    model: v2.ModelConfig
    purpose: str
    steps: int
    batch: int
    blocks: int
    warmup: int
    validation_every: int
    save_every: int
    per_family: int
    lr: float = .001
    seed: int = 6347
    accumulate: int = 1
    precision: str = "fp32"
    population: str = "any"
    split_high: bool = False
    clip_dropout: float = 0.
    analysis: str = analysis_v2.VERSION

    @classmethod
    def parse(cls, d):
        return cls(**dict(d, model=v2.ModelConfig(**d["model"])))

    def __post_init__(self):
        if self.analysis not in analysis_v2.VERSIONS:
            raise ValueError("Unknown analysis version in recipe")
        if type(self.split_high) is not bool:
            raise ValueError("Expected a boolean upper-band option")
        if type(self.clip_dropout) not in (float,int) or not 0 <= self.clip_dropout < 1:
            raise ValueError("Expected clip dropout in [0, 1)")
        if self.purpose not in ("smoke", "pilot", "pretrain") or self.precision not in ("fp32", "bf16"):
            raise ValueError("Unknown recipe type or precision")
        if self.population not in ("any", "base", "with_nitech"):
            raise ValueError("Unknown training population")
        for key in ("steps", "batch", "blocks", "validation_every", "save_every", "per_family", "accumulate"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"Expected a positive integer for {key}")
        if (not 0 < self.lr <= .01 or type(self.warmup) is not int or not 0 <= self.warmup < self.steps
                or not 4 <= self.blocks <= 500 or type(self.seed) is not int or not 0 <= self.seed < 2**31):
            raise ValueError("Invalid training hyperparameters")

    def rate(self, step):
        if self.warmup and step <= self.warmup:
            return self.lr*step/self.warmup
        fraction = (step-self.warmup)/(self.steps-self.warmup)
        return self.lr*(.55+.45*math.cos(math.pi*fraction))

    @property
    def seconds_per_step(self):
        return self.batch*self.accumulate*self.blocks*.02

    def check_data(self, meta):
        if self.purpose == "pretrain" and meta.get("resampler") != resampling.VERSION:
            raise ValueError("Rebuild the corpus with the current anti-alias filter before pretraining")
        if self.purpose != "smoke" and meta["synthetic_only"]:
            raise ValueError("Only smoke runs may use generated fixtures alone")
        if self.population != "any" and (meta["synthetic_only"] or
                ("nitech" in meta["releases"]) != (self.population == "with_nitech")):
            raise ValueError("Training population does not match the recipe")


def fingerprint():
    return {module.__name__: sha256(Path(module.__file__)) for module in
            (analysis_v2, bandwidth, dsp, harmonics, periodicity, provenance, resampling, v2,
             corpus, features, materials, nitech, objective, sampling)} | {
                "runner": sha256(Path(__file__))}


def write_checkpoint(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def reduce_batches(rows):
    return {k:float(torch.stack([r[k].detach() for r in rows]).mean()) for k in rows[0]}


def evaluate(model, panel, criterion, device, cfg):
    model.eval()
    by_family = {}
    crops = panel.panel(cfg.per_family)
    with torch.inference_mode():
        for i, name in enumerate(panel.names):
            local = crops[i*cfg.per_family:(i+1)*cfg.per_family]
            results = []
            for j in range(0, len(local), cfg.batch):
                batch = local[j:j+cfg.batch]
                x, p = panel.tensors(batch, device)
                info = criterion.validation(model, x, p, seed=cfg.seed+10007*i+j, split_high=cfg.split_high)
                results.append((len(batch), info))
            by_family[name] = {key:float(sum(n*r[key] for n, r in results)/len(local))
                               for key in results[0][1]}
            by_family[name]["peak"] = max(float(info["peak"]) for _, info in results)
    model.train()
    groups = {}
    for domain in sorted({k.split("/")[0] for k in by_family}):
        rows = [r for k,r in by_family.items() if k.startswith(domain+"/")]
        groups[domain] = {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    score = float(np.mean([r["full"] for r in groups.values()]))
    if not math.isfinite(score):
        raise ValueError("Nonfinite validation")
    return dict(score=score, domains=groups, families=by_family)


def read_batch(sampler, cfg, step):
    # Prefetch only one optimizer step. The crop schedule never depends on I/O timing.
    batch = []
    for micro in range(cfg.accumulate):
        sequence = (step-1)*cfg.accumulate+micro+1
        crops = sampler.batch(sequence, cfg.batch)
        batch.append((sequence, *sampler.tensors(crops, "cpu")))
    return batch


def train_step(model, opt, batch, device, criterion, cfg, step):
    rate = cfg.rate(step)
    for group in opt.param_groups:
        group["lr"] = rate
    opt.zero_grad(set_to_none=True)
    rows = []
    for sequence, samples, controls in batch:
        x, p = samples.to(device, non_blocking=True), controls.to(device, non_blocking=True)
        rng = torch.Generator(device=device).manual_seed(cfg.seed+sequence*1237)
        row = criterion(model, x, p, rng, regularize=True, bf16=cfg.precision == "bf16",
                        clip_dropout=cfg.clip_dropout)
        (row["loss"]/cfg.accumulate).backward()
        rows.append({k:v.detach() for k,v in row.items()})
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    metrics = {k:torch.stack([r[k] for r in rows]).mean() for k in rows[0]}
    metrics["grad"] = norm.detach()
    return metrics


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run(data, controls, cfg, out, device, *, resume=None, stop_after=None, log_every=100):
    wall_start = time.perf_counter()
    if out.exists() or out.resolve().is_relative_to(data.resolve()) or out.resolve().is_relative_to(controls.resolve()):
        raise ValueError("Use a new output directory outside the input stores")
    last = cfg.steps if stop_after is None else stop_after
    if not 1 <= last <= cfg.steps or log_every <= 0:
        raise ValueError("Invalid target step or logging interval")
    device = torch.device(device)
    if cfg.precision == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise ValueError("This recipe requires CUDA with native BF16 support")
    dataset = features.load(data, controls, full=cfg.purpose=="pretrain", version=cfg.analysis)
    cfg.check_data(dataset[0])
    train = sampling.Sampler(*dataset, seed=cfg.seed, blocks=cfg.blocks, split="train")
    valid = sampling.Sampler(*dataset, seed=cfg.seed, blocks=cfg.blocks, split="valid")
    torch.manual_seed(cfg.seed)
    model = v2.EditableCodec(cfg.model).to(device)
    criterion = objective.Objective().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(.9, .98), weight_decay=.01)
    provenance = dict(corpus=sha256(data/"corpus.json"), features=sha256(controls/"features.json"),
                      releases=dataset[0]["releases"], resampler=dataset[0].get("resampler"),
                      recipe=asdict(cfg), code=fingerprint())
    env = dict(device=str(device), torch=str(torch.__version__), numpy=np.__version__,
               threads=torch.get_num_threads(), gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None)
    start, history, best = 0, [], math.inf
    best_model = None
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state.get("format") != TRAIN_FORMAT or state["provenance"] != provenance:
            raise ValueError("Resume requires identical corpus, features, code and recipe")
        start = state["step"]
        if not 0 <= start < last:
            raise ValueError("Resume target must follow the checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["validation"]
        best = min(r["score"] for r in history)
        best_model = state["best_model"]
        del state
    out.mkdir(parents=True)
    params = sum(v.numel() for v in model.parameters())
    write_json(out/"run.json", dict(provenance=provenance, environment=env, parameters=params,
                                    start=start, target=last, resume=sha256(resume) if resume else None))
    print(cfg.purpose, start, "->", last, params, "parameters", env, flush=True)

    def weights(step):
        return dict(format=v2.FORMAT, step=step, model=model.state_dict(), provenance=provenance)

    def save(step):
        payload = dict(weights(step), format=TRAIN_FORMAT, optimizer=opt.state_dict(),
                       validation=history, best_model=best_model)
        write_checkpoint(out/"resume.pt", payload)
        write_json(out/"validation.json", history)

    def evaluate_step(step):
        nonlocal best, best_model
        result = evaluate(model, valid, criterion, device, cfg)
        history.append(dict(step=step, **result))
        print("valid", step, "score", round(result["score"], 5),
              {k:round(v["full"], 4) for k,v in result["domains"].items()}, flush=True)
        if result["score"] < best:
            best_model = {k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
            write_checkpoint(out/"best.pt", dict(weights(step), model=best_model))
            best = result["score"]

    if resume is None:
        evaluate_step(0)
        save(0)
    else:
        best_step = min(history, key=lambda r:r["score"])["step"]
        write_checkpoint(out/"best.pt", dict(weights(best_step), model=best_model))
        save(start)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elapsed, count, timings, rows, waits = 0., 0, [], [], []
    startup_s = time.perf_counter()-wall_start
    with (out/"train.jsonl").open("x", encoding="utf8") as log, ThreadPoolExecutor(1) as reader:
        pending = reader.submit(read_batch, train, cfg, start+1)
        for step in range(start+1, last+1):
            t0 = time.perf_counter()
            batch = pending.result()
            waits.append(time.perf_counter()-t0)
            if step < last:
                pending = reader.submit(read_batch, train, cfg, step+1)
            row = train_step(model, opt, batch, device, criterion, cfg, step)
            synchronize(device)
            duration = time.perf_counter()-t0
            timings.append(duration)
            elapsed += duration
            count += 1
            rows.append(row)
            if len(rows) >= log_every or step == last or step % cfg.validation_every == 0:
                metrics = reduce_batches(rows)
                event = dict(step=step, lr=cfg.rate(step), steps=len(rows), train_s=elapsed,
                             last_s=float(np.mean(timings[-len(rows):])),
                             mean_wait_s=float(np.mean(waits[-len(rows):])),
                             wall_s=time.perf_counter()-wall_start, **metrics)
                log.write(json.dumps(event, allow_nan=False)+"\n")
                log.flush()
                print("step", step, "loss", round(event["loss"], 5), "step_ms",
                      round(1000*event["last_s"], 1), flush=True)
                rows.clear()
            if step % cfg.validation_every == 0 or step == cfg.steps:
                evaluate_step(step)
            if step % cfg.save_every == 0 or step % cfg.validation_every == 0 or step == last:
                save(step)
    write_checkpoint(out/"last.pt", weights(last))
    warm = min(10, count//4)
    steady = timings[warm:]
    result = dict(step=last, steps_ran=count, train_s=elapsed, warmup_excluded=warm,
                  startup_s=startup_s, wall_s=time.perf_counter()-wall_start,
                  data_wait_s=sum(waits), data_wait_fraction=sum(waits[warm:])/sum(steady),
                  median_s=float(np.median(steady)), p95_s=float(np.percentile(steady, 95)),
                  mean_s=float(np.mean(steady)), audio_s_per_s=float(cfg.seconds_per_step/np.mean(steady)),
                  best_score=best, best_step=min(history, key=lambda r:r["score"])["step"],
                  peak_device_allocated=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                  peak_device_reserved=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None)
    write_json(out/"summary.json", result)
    print(result, flush=True)
    return result
