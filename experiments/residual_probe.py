"""What does the trained path add beyond measured levels and a fixed oscillator?"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.residual_balance import balance
from utvocal.analysis_v2 import PITCH, VERSION, analyze
from utvocal.pretrain import features
from utvocal.pretrain.sampling import Crop, Sampler
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.v2 import silence_gate
from utvocal.dsp import expand


def fixed_panel(panel, limit):
    # Distinct validation recordings with the same 1.2 s positions as generalization_v2.
    for j, name in enumerate(panel.names):
        rng = np.random.default_rng([7721, j])
        ids = panel.groups[name]
        for k in rng.permutation(len(ids))[:limit]:
            i = ids[int(k)]
            row = panel.items[i]
            offset = int(rng.integers(0, row["blocks"]-panel.blocks+1))
            yield Crop(i, row["start"]+offset, panel.blocks)


def verify_recordings(panel, crops, *, version=VERSION):
    """Replay every selected complete take. Does not attest unused training/test files."""
    for idx in sorted({c.index for c in crops}):
        row = panel.items[idx]
        sl = slice(row["start"],row["start"]+row["blocks"])
        wave = panel.pcm[sl].reshape(-1)
        if hashlib.sha256(wave).hexdigest()!=row["pcm_sha256"]:
            raise ValueError("Validation PCM changed for "+row["id"])
        controls = analyze(wave,row["mode"],version=version)
        if not np.allclose(controls,panel.frames[sl].reshape(controls.shape),rtol=1e-5,atol=2e-4):
            raise ValueError("Validation controls changed for "+row["id"])


def metrics(model, reference, residuals, original, tone, gate):
    """Per recording. The reference residual is the part that the network must regenerate."""
    r = torch.cat([reference, *residuals.values()], dim=0)
    x = torch.cat([original, *((y+tone)*gate for y in residuals.values())], dim=0)
    eps = 1e-8
    mag = model.spectrum(r).abs()
    full = model.spectrum(x).abs()
    norm = lambda a: a.square().mean((1,2)).clamp_min(0).sqrt()
    sc = norm(mag[1:]-mag[:1])/norm(mag[:1]).clamp_min(1e-4)
    sc_full = norm(full[1:]-full[:1])/norm(full[:1]).clamp_min(1e-4)
    log_mae = (torch.log1p(1000*mag[1:])-torch.log1p(1000*mag[:1])).abs().mean((1,2))
    time = (r[1:]-r[:1]).abs().mean(1)/r[:1].abs().mean().clamp_min(1e-4)
    dot = (r[1:]*r[:1]).mean(1)
    corr = dot/(r[1:].square().mean(1)*r[:1].square().mean()).sqrt().clamp_min(eps)
    # 2 ms RMS envelope, retaining attacks and tails.
    energy = r.reshape(len(r), -1, 96).square().mean(-1).sqrt()
    onset = (energy[1:]-energy[:1]).abs().mean(1)/energy[:1].mean().clamp_min(1e-4)
    groups = {"residual_sc":sc, "log":log_mae, "normalized_mae":time, "coherence":corr,
              "envelope_2ms":onset, "wave_sc":sc_full, "peak":x[1:].abs().amax(1)}
    values = torch.stack(list(groups.values()), 1).cpu().tolist()
    return {key:dict(zip(groups, row)) for key,row in zip(residuals, values)}


@torch.inference_mode()
def assess(codec, sampler, crops):
    rows = []
    model = codec.model
    for j, crop in enumerate(crops):
        record = sampler.items[crop.index]
        x, p = sampler.tensors([crop], codec.device)
        signature = hashlib.sha256(x.cpu().numpy())
        signature.update(p.cpu().numpy())
        noise = torch.randn(x.shape, device=x.device, generator=torch.Generator(
            device=x.device).manual_seed(99173+j))
        s = model.spectrum(x)
        z = model.encode_spectrum(s, p)
        q = model.carrier.quadrature(model.carrier.analyze_phase(x, p))
        tone = model.carrier(p, p[..., PITCH:PITCH+1], q)
        gate = expand(silence_gate(p), x.shape[1]).squeeze(2)
        ref = model.synthesize(s*model.support(p))
        white = model.amplitude(p)*model.support(p)*model.spectrum(noise)*math.sqrt(8/3)
        # Same measured controls. The noise baseline also receives a band-energy
        # correction on every band to avoid an artificially weak comparison.
        residuals = dict(full=model.synthesize(model.residual(z,p,noise)),
                         muted=model.synthesize(model.residual(torch.zeros_like(z),p,noise)),
                         rolled=model.synthesize(model.residual(z.roll(z.shape[1]//2, 1),p,noise)),
                         noise=model.synthesize(balance(model, white, p)))
        score = metrics(model, ref, residuals, x, tone, gate)
        rows.append(dict(source=record["source_sha256"], input_sha256=signature.hexdigest(),
                         family=record["family"], style=record["style"],
                         start=crop.start-record["start"], reference_rms=float(ref.square().mean().sqrt()),
                         systems=score))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"]].append(r)
        groups[r["family"].split("/")[0]].append(r)
    report = {}
    for name, items in groups.items():
        result = {}
        for kind in items[0]["systems"]:
            values = [r["systems"][kind] for r in items]
            med = {k:float(np.median([r[k] for r in values])) for k in values[0]}
            changes = [r["systems"]["full"]["residual_sc"]-d["residual_sc"] for r,d in zip(items,values)]
            result[kind] = dict(median=med, mean_delta=float(np.mean(changes)),
                                full_better=sum(d < 0 for d in changes), peaks_over_one=sum(d["peak"]>1 for d in values))
        report[name] = dict(count=len(items), quiet=sum(r["reference_rms"] < 1e-4 for r in items), arms=result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--max-per-family", type=int, default=32)
    parser.add_argument("--verify-recordings",action="store_true",
                        help="Verify selected full recordings and replay controls instead of hashing unused files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if (args.out.exists() or any(args.out.resolve().is_relative_to(s.resolve()) for s in (args.data,args.features))
            or args.max_per_family < 1):
        parser.error("Use a new report outside the dataset and a positive count")
    torch.set_num_threads(2)
    store = features.load(args.data, args.features, full=True,verify=not args.verify_recordings)
    panel = Sampler(*store, seed=7721, blocks=60, split="valid")
    crops = list(fixed_panel(panel, args.max_per_family))
    if args.verify_recordings:
        meta = json.loads((args.features/"features.json").read_text(encoding="utf8"))
        verify_recordings(panel,crops,version=features.extractor(meta))
    report = dict(corpus=sha256(args.data/"corpus.json"), features=sha256(args.features/"features.json"),
                  device=args.device, torch=str(torch.__version__), numpy=np.__version__, models={},
                  path="raw_residual_without_upper_share",
                  verification="selected_recordings_and_replay" if args.verify_recordings else "full_store_sha256")
    for path in args.checkpoint:
        codec = V2Codec(path, args.device)
        if any(codec.provenance[k] != report[k] for k in ("corpus","features")):
            raise ValueError("Do not compare different corpora or preprocessing with this test")
        if codec.checkpoint in report["models"]:
            raise ValueError("Duplicate checkpoint")
        scores = assess(codec, panel, crops)
        summary = summarize(scores)
        report["models"][codec.checkpoint] = dict(config=codec.provenance["recipe"]["model"],
                                                  step=codec.step, summary=summary, cases=scores)
        print(path, codec.step)
        for group, r in summary.items():
            print(group, "residual SC", {k:round(v["median"]["residual_sc"], 4) for k,v in r["arms"].items()},
                  "beats shaped noise", r["arms"]["noise"]["full_better"], "/", r["count"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
