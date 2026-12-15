"""Compare explicit envelopes and learned readouts, without changing the V1 decoder."""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.factorial_pitch import (F0, PEAKS, SEEDS, TILTS, analyze_group, centered,
                                         fixture, measure_lines, response)
from experiments.numeric_audit import descriptor
from experiments.vowel_probe import (CONTEXTS, LOG_RANGE, harmonic_profile, pack_envelope,
                                     read_envelope, templates)
from utvocal.codec import analyze
from utvocal.dsp import HOP
from utvocal.harmonics import confidence, sample_bins
from utvocal.inference import LocalCodec, load_audio
from utvocal.provenance import sha256
from utvocal.training import read_set
from utvocal.voicebank import scan, resolve_entry


SMALL = (160, 320, 480, 640, 800, 1000, 1200, 1450, 1700, 2000, 2350, 2700, 3100,
         3600, 4500, 5900)
MEDIUM = tuple(range(125, 2751, 125)) + (2950, 3150, 3350, 3550, 3800, 4100, 4500, 5000, 5600, 6400)
DENSE = tuple(range(80, 6401, 80))


def interpolate(values, knots, positions):
    grid = values.new_tensor(knots)
    right = torch.searchsorted(grid, positions.contiguous()).clamp(1, len(knots)-1)
    left = right-1
    amount = ((positions-grid[left])/(grid[right]-grid[left])).clamp(0, 1)
    return torch.lerp(values.gather(-1, left), values.gather(-1, right), amount)


def sampled(profile, hz, knots):
    logs = sample_bins(profile, profile.new_tensor(knots)/hz-1)
    return (logs-logs.amax(-1, keepdim=True)).clamp_min(-LOG_RANGE)


class Lift(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Linear(128, 128),
                                 nn.GELU(), nn.Linear(128, len(DENSE)))
        self.residual = residual

    def forward(self, x):
        if self.residual:
            skip = interpolate(x, SMALL, x.new_tensor(DENSE).expand(*x.shape[:-1], -1))
            return skip+self.net(x*.25)
        return self.net(x*5)


def training_frames(p, x):
    hz = 440*torch.exp2(p[..., 23:24]/1200)
    good = confidence(p)[..., 0] > .85
    profile = harmonic_profile(x, hz, torch.arange(1, 41, device=x.device).float())
    return (p[..., 3:19][good], sampled(profile, hz, SMALL)[good], sampled(profile, hz, DENSE)[good])


def train(folder, device, steps, include_synth):
    torch.manual_seed(129)
    rows = [training_frames(p, x) for meta, x, p in read_set(folder, device)
            if meta["role"] in ("train", "extra") and meta["family"] == "ojama"]
    if include_synth:
        rng = np.random.default_rng(341)
        # New continuous shapes, frequencies and phases. Do not train on the test grid.
        for _ in range(32):
            signals = np.stack([fixture(rng.uniform(125, 550), rng.uniform(
                [250, 800, 2000], [850, 2500, 3500]), rng.uniform(-11, -2), rng.integers(500, 100000))
                for _ in range(16)])
            params = np.stack([analyze(x) for x in signals])
            rows.append(training_frames(torch.tensor(params, device=device), torch.tensor(signals, device=device)))
    source, coarse, teacher = [torch.cat(items) for items in zip(*rows)]
    direct, refine = Lift(False).to(device), Lift(True).to(device)
    opt = torch.optim.AdamW([*direct.parameters(), *refine.parameters()], lr=.003)
    history = []
    for step in range(1, steps+1):
        if step == int(.8*steps):
            opt.param_groups[0]["lr"] = .0006
        ix = torch.randint(0, len(source), (256,), device=device)
        losses = []
        for pred in [direct(source[ix]), refine(coarse[ix])]:
            truth = teacher[ix]
            delta = pred-truth
            center = delta-delta.mean(-1, keepdim=True)
            amp = (F.normalize(pred.exp(), dim=-1)-F.normalize(truth.exp(), dim=-1)).square()
            losses.append(F.smooth_l1_loss(center, torch.zeros_like(center), beta=.15) + amp.sum(-1).mean())
        opt.zero_grad(set_to_none=True)
        sum(losses).backward()
        torch.nn.utils.clip_grad_norm_([*direct.parameters(), *refine.parameters()], 1., error_if_nonfinite=True)
        opt.step()
        if step % 500 == 0 or step == steps:
            history.append(dict(step=step, direct=losses[0].item(), refine=losses[1].item()))
            print(history[-1], flush=True)
    return direct.eval(), refine.eval(), dict(frames=len(source), history=history, include_synth=include_synth)


@torch.inference_mode()
def decode(codec, audio, direct, refine, targets, callback):
    device, model, head = codec.device, codec.model, codec.head
    packet = codec.encode(audio)
    p = torch.tensor(packet.frames, device=device)[None]
    z = torch.tensor(packet.z, device=device)[None]
    x = torch.tensor(np.pad(audio, (0, len(packet.frames)*HOP-len(audio))), device=device)[None]
    tone, noise = model.sources(p, torch.Generator(device=device).manual_seed(421))
    spec = sum(model.components(z, model.controls(p), tone, noise))*model.scale
    strength = confidence(p)
    residual = model.synthesize(head.residual(spec, strength))
    rms = torch.exp(5*p[..., :1])
    hz = 440*torch.exp2(p[..., 23:24]/1200)
    profile = harmonic_profile(x, hz, head.orders)
    code = pack_envelope(profile, hz, strength)
    small = sampled(profile, hz, SMALL)
    medium = sampled(profile, hz, MEDIUM)
    def predict(model, inputs):
        # The loss is gain-invariant. Recenter before the oscillator's log clamps.
        logs = model(inputs)
        return (logs-logs.amax(-1, keepdim=True)).clamp_min(-LOG_RANGE)

    learned = predict(direct, p[..., 3:19])
    refined = predict(refine, small)
    pooled = strength.unflatten(1, (-1, 4))
    medium_50 = (medium.unflatten(1, (-1, 4))*pooled).sum(2)/pooled.sum(2).clamp_min(1e-6)
    quant = (medium_50*(-255/LOG_RANGE)).round().clamp(0, 255)*(-LOG_RANGE/255)
    restored = F.interpolate(quant.transpose(1, 2), scale_factor=4, mode="linear",
                             align_corners=False).transpose(1, 2)
    for name, f0 in targets.items():
        target_hz = torch.full_like(hz, f0)
        freq = target_hz*head.orders
        logs = dict(grid40=read_envelope(code, target_hz, head.orders),
                    old16=sample_bins(learned, freq/80-1),
                    new16=interpolate(small, SMALL, freq),
                    refined16=sample_bins(refined, freq/80-1),
                    new32=interpolate(medium, MEDIUM, freq),
                    packed32=interpolate(restored, MEDIUM, freq))
        for arm, pred in logs.items():
            signal = head.synthesize_partials(pred, 1200*torch.log2(target_hz/440), strength, rms)
            out = (residual+signal)[0, :len(audio)].cpu().numpy()
            if not np.isfinite(out).all():
                raise ValueError("Invalid synthesis")
            callback(name, arm, out)


def analytic(codec, direct, refine):
    results = {f: {} for f in F0}
    for peaks in PEAKS:
        for tilt in TILTS:
            for seed in SEEDS:
                for f0 in F0:
                    for target in F0:
                        hz = np.arange(target, 4001, target)
                        truth = centered(response(hz, peaks, tilt))
                        results[target].setdefault("truth", []).append(truth)

                    def observe(target, arm, audio):
                        hz = np.arange(target, 4001, target)
                        results[target].setdefault(arm, []).append(measure_lines(audio, hz, bands=True))

                    decode(codec, fixture(f0, peaks, tilt, seed), direct, refine,
                           dict(zip(F0, F0)), observe)
    metrics = {}
    for f, arms in results.items():
        hz = np.arange(f, 4001, f)
        cubes = {arm:np.reshape(x, (len(PEAKS), len(TILTS), len(SEEDS), len(F0), -1)) for arm, x in arms.items()}
        metrics[f] = {arm: analyze_group(values, cubes["truth"], hz) for arm, values in cubes.items()}
    return {arm:{k:float(np.mean([metrics[f][arm][k] for f in F0])) for k in group}
            for arm, group in metrics[F0[0]].items()}


def real(codec, direct, refine, bank, report):
    inventory = scan(bank)
    rows = {}
    for row in report["records"]:
        meta, layer, ctx = row["source"], row["layer"], row["ctx"]
        if ctx not in CONTEXTS:
            raise ValueError("Expected the original expanded pre-study report")
        path = bank/resolve_entry(inventory, meta["alias"])["wav"]
        if sha256(path) != meta["file_sha256"]:
            raise ValueError("Recording changed")
        original = load_audio(path, start=meta["start"], stop=meta["stop"])
        midi = report["profile"]["layers_midi"][layer]
        targets = {s:440*2**((midi-69+s)/12) for s in (-12, 0, 12)}
        groups = rows.setdefault(layer, {})
        truth = descriptor(original[meta["pre"]:])
        groups.setdefault("raw", {}).setdefault(ctx, []).append(truth)

        def observe(shift, arm, out):
            feat = descriptor(out[meta["pre"]:])
            groups.setdefault(f"{arm}:{shift}", {}).setdefault(ctx, []).append(feat)

        decode(codec, original, direct, refine, targets, observe)
    summary = {}
    for arm in next(iter(rows.values())):
        hits, fixed, mae = 0, 0, []
        for layer, data in rows.items():
            reps = data[arm]
            for key, accum in [(reps, "self"), (dict(reps, V=data["raw"]["V"]), "fixed")]:
                total = sum(int(np.sum(np.array(g["margin"])>0)) for g in templates(key).values())
                if accum == "self":
                    hits += total
                else:
                    fixed += total
            for ctx in CONTEXTS:
                if ctx != "V":
                    mae.extend(abs(np.array(reps[ctx])-np.array(data["raw"][ctx])).mean(1))
        if len(mae) != 160:
            raise ValueError("Incomplete comparison")
        summary[arm] = dict(matched=hits, fixed=fixed, same_source_mae_db=float(np.mean(mae)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--data", type=Path, default=Path("data/multi"))
    parser.add_argument("--report", type=Path, default=Path("outputs/decoupling/expanded/report.json"))
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--add-synth", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()) or args.steps < 1:
        parser.error("Require a new output outside the bank and positive steps")
    t0 = time.monotonic()
    torch.set_num_threads(3)
    report = json.loads(args.report.read_text(encoding="utf8"))
    codec = LocalCodec(args.base, args.device, pitch_head=args.head)
    if (codec.checkpoint != report["profile"]["base_sha256"] or sha256(args.head) != report["profile"]["head_sha256"]
            or sha256(args.data/"manifest.json") != codec.training_info["manifest"]):
        parser.error("Different training or control data")
    direct, refine, stats = train(args.data, args.device, args.steps, args.add_synth)
    cross = analytic(codec, direct, refine)
    print(cross, flush=True)
    units = real(codec, direct, refine, args.bank, report)
    print(units, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(dict(report=sha256(args.report), manifest=codec.training_info["manifest"], training=stats,
                       analytic=cross, units=units, elapsed=time.monotonic()-t0), stream, indent=2, allow_nan=False)
