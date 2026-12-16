"""Compare frozen 200 Hz code generators with matched decoder noise on distinct recordings."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import latent_data, latent_metrics, residual_probe
from experiments.pair_residual import describe
from experiments.residual_balance import balance
from utvocal import analysis_v2 as ac, latent
from utvocal.dsp import expand
from utvocal.pretrain.sampling import Sampler
from utvocal.provenance import sha256
from utvocal.v2 import silence_gate


def generators(codec, args, panel, source):
    gaussian, a = latent.Predictor.load(args.gaussian, codec)
    flow, b = latent.Predictor.load(args.flow, codec)
    if (gaussian.config.kind != "gaussian" or flow.config.kind != "flow"
            or any(a[k] != b[k] for k in ("code_store", "data", "families", "model"))
            or a["model"] != sha256(Path(latent.__file__)) or a["dry"] != args.dry or b["dry"] != args.dry
            or any(q[k] != value for k, value in source.items() for q in (a, b))
            or set(panel.names).intersection(a["families"]) or not a["families"]
            or any(not torch.equal(x, y) for x, y in zip(gaussian.coords.buffers(),
                                                          flow.coords.buffers(), strict=True))):
        raise ValueError("Require comparable frozen predictors, codecs, sources and disjoint performers")
    return gaussian, flow, a["code_store"]


@torch.inference_mode()
def render(codec, gaussian, flow, p, spectrum, seed, noise, *, budgets, solver):
    model = codec.model
    truth = model.encode_spectrum(spectrum, p)
    mu = latent.pack(gaussian.predict(p, mean=True, seed=seed))
    draw = latent.pack(gaussian.predict(p, seed=seed))
    rng = torch.Generator(device=p.device).manual_seed(seed)
    iid = torch.randn((*p.shape[:2], gaussian.config.channels), device=p.device, generator=rng)
    codes = dict(oracle=truth, zero=torch.zeros_like(truth), marginal=latent.pack(flow.coords.codes(iid)),
                 mean=mu, gaussian=draw)
    for count in budgets:
        codes["flow"+str(count)] = latent.pack(flow.predict(p, seed=seed, evaluations=count, solver=solver))
    z = torch.cat(list(codes.values()))
    params = p.expand(len(z), -1, -1)
    states = model.residual(z, params, noise.expand(len(z), -1))
    white = model.spectrum(noise)*model.amplitude(p)*model.support(p)*np.sqrt(8./3.)
    specs = dict(noise=white, balanced=balance(model, white, p))
    specs.update(zip(codes, states.split(1), strict=True))
    wave = model.synthesize(torch.cat(list(specs.values())))
    return dict(zip(specs, wave.split(1), strict=True))


def average(draws):
    if not draws or not draws[0]:
        raise ValueError("No measured systems")
    out = {}
    for name, row in draws[0].items():
        out[name] = {}
        for field in row:
            values = [d[name][field] for d in draws]
            out[name][field] = float(max(values) if field == "peak" else np.mean(values))
    return out


@torch.inference_mode()
def assess(codec, gaussian, flow, panel, selected, *, budgets, solver, draws):
    if panel.split not in ("valid", "test") or draws < 1:
        raise ValueError("Use held-out recordings and at least one draw")
    model = codec.model
    results = []
    for i, crop in enumerate(selected):
        item = panel.items[crop.index]
        wave, p = panel.tensors([crop], codec.device)
        digest = hashlib.sha256(wave.cpu().numpy())
        digest.update(p.cpu().numpy())
        spectrum = model.spectrum(wave)
        ref = model.synthesize(spectrum*model.support(p))
        # Match the source phase on the fixed carrier for an isolated code
        # comparison. No predictor gets this phase or the source spectrum.
        q = model.carrier.quadrature(model.carrier.analyze_phase(wave, p))
        tone = model.carrier(p, p[..., ac.PITCH:ac.PITCH+1], q)
        gate = expand(silence_gate(p), wave.size(1)).squeeze(-1)
        scores = []
        for j in range(draws):
            stream = i+10007*j
            rng = torch.Generator(device=codec.device).manual_seed(99173+stream)
            noise = torch.randn(wave.shape, generator=rng, device=codec.device)
            versions = render(codec, gaussian, flow, p, spectrum, 13019+stream, noise,
                              budgets=budgets, solver=solver)
            metrics = residual_probe.metrics(model, ref, versions, wave, tone, gate)
            texture, windows = latent_metrics.texture(model, ref, versions, p)
            for k, value in texture.items():
                metrics[k].update(value)
            scores.append(metrics)
        results.append(dict(family=item["family"], style=item["style"], source=item["source_sha256"],
                            start=crop.start-item["start"], input_sha256=digest.hexdigest(),
                            reference_rms=float(ref.square().mean().sqrt()), windows=windows,
                            systems=average(scores)))
        if (i+1) % 32 == 0:
            print("checked", i+1, "/", len(selected), flush=True)
    return results


def summary(rows, *, repeats=2000):
    """Bootstrap recordings within family. A draw is not an independent singer."""
    if not rows or len({r["source"] for r in rows}) != len(rows):
        raise ValueError("Require distinct held-out source recordings")
    groups = defaultdict(list)
    for row in rows:
        name = row["family"]
        groups[name].append(row)
        groups[name.split("/")[0]].append(row)
    out = {}
    for name, panel in sorted(groups.items()):
        panel_out = dict(n=len(panel), upper_windows=sum(q["windows"] for q in panel),
                         upper_clips=sum(q["windows"] > 0 for q in panel), systems={})
        for treatment in panel[0]["systems"]:
            fields = sorted(set().union(*(r["systems"][treatment] for r in panel)))
            report = {}
            for k in fields:
                selected = [r for r in panel if k in r["systems"][treatment]]
                family = defaultdict(list)
                for j, item in enumerate(selected):
                    family[item["family"]].append(j)
                rng = np.random.default_rng(4173)
                idx = np.concatenate([rng.choice(v, (repeats, len(v))) for _, v in sorted(family.items())], 1)
                a = np.array([r["systems"]["noise"][k] for r in selected])
                b = np.array([r["systems"][treatment][k] for r in selected])
                report[k] = dict(n=len(a), **describe(a, b, idx))
            panel_out["systems"][treatment] = report
        out[name] = panel_out
    return out


def run(args):
    t0 = time.perf_counter()
    codec, store, source = latent_data.load_source(args.data, args.features, args.checkpoint, args.device, args.dry)
    panel = Sampler(*store, blocks=args.blocks, split=args.split, seed=7721)
    gaussian, flow, training_hash = generators(codec, args, panel, source)
    chosen = list(residual_probe.fixed_panel(panel, args.limit))
    rows = assess(codec, gaussian, flow, panel, chosen, budgets=args.budgets, solver=args.solver, draws=args.draws)
    report = summary(rows)
    return dict(inputs=source, predictors=dict(gaussian=sha256(args.gaussian), flow=sha256(args.flow)),
                script=sha256(Path(__file__)), metrics=sha256(Path(latent_metrics.__file__)),
                code_store=training_hash, codec=codec.checkpoint, split=panel.split, dry=args.dry,
                device=args.device, torch=str(torch.__version__), limit=args.limit, blocks=args.blocks,
                solver=args.solver, budgets=args.budgets, draws=args.draws, summary=report, cases=rows,
                elapsed_s=time.perf_counter()-t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "checkpoint", "gaussian", "flow", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=60)
    parser.add_argument("--solver", choices=("midpoint", "euler"), default="midpoint")
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json" or min(args.limit, args.draws) < 1
            or min(args.budgets) < 1 or max(args.budgets) > 64 or len(set(args.budgets)) != len(args.budgets)
            or (args.solver == "midpoint" and any(n%2 for n in args.budgets))
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.features))):
        parser.error("Use a fresh report, nonempty panel and valid network evaluation budgets")
    torch.set_num_threads(2)
    result = run(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for group in ("vocalset", "generated"):
        if group in result["summary"]:
            stats = result["summary"][group]
            for treatment, row in stats["systems"].items():
                print(group, stats["n"], treatment, *(round(row[k]["new"], 4)
                      for k in ("bands_db", "flatness_db", "fine_tv", "residual_sc")))
