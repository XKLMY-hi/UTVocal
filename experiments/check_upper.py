"""Validate upper harmonic synthesis on the exact previously audited residual panel.

Cross both shaped noise and the 8-evaluation flow. Measure control estimates
and realized harmonic concentration independently. Keep identity and explicit
pitch claims separate from this high-band experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import check_latent as report, latent_metrics, residual_probe, upper_data
from utvocal import analysis_v2 as ac, latent, upper_pitch, upper_prior
from utvocal.dsp import expand
from utvocal.pretrain import features, sampling
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.v2 import silence_gate, strength


def read_panel(args, codec, proof):
    baseline = json.loads(args.panel.read_text(encoding="utf8"))
    hashes = upper_data.source_hashes(args.data, args.features)
    if (not all(v == proof[k] == codec.provenance[k] for k, v in hashes.items())
            or baseline["inputs"] != hashes or baseline["codec"] != codec.checkpoint
            or codec.analysis != ac.REFINED or baseline["dry"] != proof["dry"]
            or baseline["split"] not in ("valid", "test")
            or baseline["predictors"]["flow"] != sha256(args.flow)
            or baseline["metrics"] != sha256(Path(latent_metrics.__file__))
            or proof["model"] != sha256(Path(upper_prior.__file__))):
        raise ValueError("Incompatible codec, estimator or reference report")
    # The prior full audit already hashed the complete PCM and control stores.
    # Check content hashes of *both* PCM and controls on every selected crop below.
    store = features.load(args.data, args.features, verify=False, version=codec.analysis)
    panel = sampling.Sampler(*store, seed=7721, blocks=baseline["blocks"], split=baseline["split"])
    if store[0]["synthetic_only"] != proof["dry"] or set(proof["families"]).intersection(panel.names):
        raise ValueError("Overlapping families or incompatible smoke data")
    crops = list(residual_probe.fixed_panel(panel, baseline["limit"]))
    if len(crops) != len(baseline["cases"]):
        raise ValueError("Different recordings")
    return baseline, panel, crops


def validate_crop(panel, crop, case, x, p):
    item = panel.items[crop.index]
    digest = hashlib.sha256(x.cpu().numpy())
    digest.update(p.cpu().numpy())
    if (case["source"] != item["source_sha256"] or case["family"] != item["family"]
            or crop.start-item["start"] != case["start"] or digest.hexdigest() != case["input_sha256"]):
        raise ValueError("Changed waveform, controls or sampling position")


def power_metrics(p, truth, amounts):
    strong = (strength(p)[..., 0] >= .85)
    out = {}
    if strong.any():
        for k, y in amounts.items():
            if k == "sharp":
                y = y*((y-.07)/.2).clamp(0., 1.)
            err = (y-truth)[strong]
            out[k] = dict(share_mae=float(err.abs().mean()), share_bias=float(err.mean()))
    return out, int(strong.sum())


@torch.inference_mode()
def estimate(codec, prior, flow, x, p, i, draws):
    model = codec.model
    target = p[..., ac.PITCH:ac.PITCH+1]
    label = upper_pitch.analyze(x[0].cpu().numpy(), p[0].cpu().numpy(), first=upper_pitch.FIRST)
    truth = torch.from_numpy(label)[None].to(codec.device)
    prediction = prior.predict(p)
    amounts = dict(none=torch.zeros_like(truth), constant=prior.predict(p, constant=True),
                   learned=prediction, sharp=prediction, measured=truth)
    measures, strong = power_metrics(p, truth, amounts)
    # A fixed harmonic carrier retains recorded phase only for this isolated
    # metric. Neither generator sees that phase. Every draw shares its noise.
    ref = model.synthesize(model.spectrum(x)*model.support(p))
    q = model.carrier.quadrature(model.carrier.analyze_phase(x, p))
    tone = model.carrier(p, target, q)
    gate = expand(silence_gate(p), x.size(1)).squeeze(-1)
    results = []
    for j in range(draws):
        stream = i+10007*j
        rng = torch.Generator(device=codec.device).manual_seed(99173+stream)
        noise = torch.randn(x.shape, generator=rng, device=codec.device)
        z = latent.pack(flow.predict(p, seed=13019+stream, evaluations=8, solver="midpoint"))
        raw = model.spectrum(noise)*model.amplitude(p)*model.support(p)*np.sqrt(8./3.)
        diffuse = dict(noise=raw, flow8=model.residual(z, p, noise))
        specs = {}
        # Process several conditions at once, constructing the oscillator
        # with the supplied pitch, never an estimated source pitch.
        for arm, spectrum in diffuse.items():
            specs[arm] = spectrum
            for k, y in amounts.items():
                if k != "none":
                    specs[arm+"/"+k] = upper_prior.apply(model, p, spectrum, target, y, sharpen=k == "sharp")
        audio = model.synthesize(torch.cat(list(specs.values())))
        waves = dict(zip(specs, audio.split(1), strict=True))
        metrics = residual_probe.metrics(model, ref, waves, x, tone, gate)
        text, windows = latent_metrics.texture(model, ref, waves, p)
        for name, values in text.items():
            metrics[name].update(values)
            if measures:
                mode = name.split("/")[-1] if "/" in name else "none"
                metrics[name].update(measures[mode])
        results.append(metrics)
    return report.average(results), strong, windows


def run(args):
    start = time.perf_counter()
    codec = V2Codec(args.checkpoint, args.device)
    prior, proof = upper_prior.Prior.load(args.prior, codec)
    flow, check = latent.Predictor.load(args.flow, codec)
    panel, sampler, crops = read_panel(args, codec, proof)
    if (proof["codes"] != check["data"] or proof["families"] != check["families"]
            or flow.config.kind != "flow"):
        raise ValueError("Need the matched flow and upper models")
    rows = []
    for i, (crop, item) in enumerate(zip(crops, panel["cases"], strict=True)):
        x, p = sampler.tensors([crop], codec.device)
        validate_crop(sampler, crop, item, x, p)
        metrics, strong, windows = estimate(codec, prior, flow, x, p, i, args.draws)
        if windows != item["windows"]:
            raise ValueError("Changed benchmark support")
        rows.append(dict(family=item["family"], style=item["style"], source=item["source"],
                         windows=windows, strong=strong, systems=metrics))
        if (i+1)%32 == 0:
            print(i+1, "/", len(crops), flush=True)
    return dict(split=panel["split"], dry=proof["dry"], blocks=panel["blocks"],
                script=sha256(Path(__file__)), learned=sha256(args.prior), panel=sha256(args.panel),
                flow=sha256(args.flow), draws=args.draws, cases=rows, summary=report.summary(rows),
                device=args.device, seconds=time.perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "checkpoint", "panel", "flow", "prior", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--draws", type=int, default=3)
    a = parser.parse_args()
    if a.out.exists() or a.draws < 1 or any(a.out.resolve().is_relative_to(v.resolve())
                                          for v in (a.data, a.features)):
        parser.error("Use a fresh report outside the inputs and a positive draw count")
    torch.set_num_threads(1)
    results = run(a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(results, f, allow_nan=False, indent=2)
    for group in ("vocalset", "generated"):
        if group in results["summary"]:
            for k, row in results["summary"][group]["systems"].items():
                print(group, k, *(round(row[m]["new"], 4) if m in row else None
                                 for m in ("share_mae", "upper_harmonics", "bands_db", "wave_sc")))
