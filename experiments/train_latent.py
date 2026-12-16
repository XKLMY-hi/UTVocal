"""Fit a one-pass Gaussian or conditional flow on identical frozen training crops."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import latent_data
from utvocal import latent
from utvocal.provenance import sha256


@dataclass(frozen=True)
class Options:
    steps: int = 5000
    batch: int = 16
    lr: float = .001
    seed: int = 391
    warmup: int = 200

    def __post_init__(self):
        if (min(self.steps, self.batch) < 1 or not 0 <= self.seed < 2**31
                or not 0 < self.lr <= .01 or not 0 <= self.warmup < self.steps):
            raise ValueError("Invalid predictor training options")

    def rate(self, step):
        if step <= self.warmup:
            return self.lr*step/self.warmup
        pos = (step-self.warmup)/(self.steps-self.warmup)
        return self.lr*(.55+.45*math.cos(math.pi*pos))


def fit(samples, config, options, device, *, report=None, interval=250):
    if samples.ndim != 3 or samples.size(-1) != latent.CONDITIONS+config.channels or len(samples) < 1:
        raise ValueError("Training data and network geometry must match")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(options.seed)
        net = latent.Predictor(config)
    # CPU double precision for global whitening. Keep just one unnormalized
    # tensor on the GPU. Normalize the current minibatch on the fly.
    net.coords.fit(samples[..., :latent.CONDITIONS], samples[..., latent.CONDITIONS:])
    net.to(device)
    data = samples.to(device)
    choice = torch.Generator(device=device).manual_seed(options.seed+17)
    noise = torch.Generator(device=device).manual_seed(options.seed+39)
    opt = torch.optim.AdamW(net.parameters(), lr=options.lr, weight_decay=.01)
    window = []
    history = []
    start = time.perf_counter()
    for i in range(1, options.steps+1):
        select = torch.randint(0, len(data), (options.batch,), generator=choice, device=device)
        batch = data.index_select(0, select)
        x = net.coords.inputs(batch[..., :latent.CONDITIONS])
        z = net.coords.targets(batch[..., latent.CONDITIONS:])
        opt.param_groups[0]["lr"] = lr = options.rate(i)
        opt.zero_grad(set_to_none=True)
        loss = net.loss(x, z, rng=noise)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        window.append(torch.stack((loss.detach(), norm.detach())))
        if i % interval == 0 or i == options.steps:
            objective, gradient = torch.stack(window).mean(0).tolist()
            if not math.isfinite(objective):
                raise ValueError("Nonfinite training loss")
            item = dict(step=i, lr=lr, loss=objective, preclip=gradient,
                        seconds=time.perf_counter()-start)
            history.append(item)
            if report is not None:
                report(item)
            window.clear()
    return net.eval(), history


def run(a):
    info, samples = latent_data.load(a.data, dry=a.dry)
    config = latent.Config(kind=a.kind, width=a.width, depth=a.depth, channels=info["channels"])
    options = Options(steps=a.steps, batch=a.batch, lr=a.lr, seed=a.seed, warmup=a.warmup)
    a.out.mkdir(exist_ok=False, parents=True)
    proof = dict(config=asdict(config), train=asdict(options), script=sha256(Path(__file__)),
                 model=sha256(Path(latent.__file__)), data=sha256(a.data/"manifest.json"),
                 codec=info["codec"], code_store=info["sha256"], families=info["families"],
                 dry=a.dry, corpus=info["corpus"], features=info["features"], device=a.device,
                 torch=str(torch.__version__), numpy=np.__version__, credits=info["credits"])
    with (a.out/"run.json").open("x", encoding="utf8") as f:
        json.dump(proof, f, allow_nan=False, ensure_ascii=False, indent=2)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with (a.out/"history.jsonl").open("x", encoding="utf8") as stream:
        def log(item):
            stream.write(json.dumps(item, allow_nan=False)+"\n")
            stream.flush()
            print(a.kind, item["step"], round(item["loss"], 5), round(item["seconds"], 2), "s", flush=True)

        net, history = fit(samples, config, options, a.device, report=log)
    dest = a.out/"predictor.pt"
    net.save(dest, proof)
    result = dict(parameters=sum(p.numel() for p in net.parameters()),
                  gpu_bytes=torch.cuda.max_memory_allocated() if a.device == "cuda" else None,
                  sha256=sha256(dest), elapsed_s=time.perf_counter()-start, last=history[-1])
    with (a.out/"summary.json").open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("gaussian", "flow"), required=True)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for field, val in asdict(Options()).items():
        parser.add_argument("--"+field, type=type(val), default=val)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        parser.error("Use a new directory outside the code store")
    torch.set_num_threads(2)
    print(run(args))
