"""Swap post-encoding A or Z between vowels at matched nominal pitch and onset."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.factorial_pitch import F0, PEAKS, SEEDS, TILTS, fixture, measure_lines
from experiments.numeric_audit import descriptor
from utvocal.dsp import HOP
from utvocal.harmonics import features
from utvocal.inference import LocalCodec, load_audio
from utvocal.provenance import sha256
from utvocal.voicebank import resolve_entry, scan


def transfer(source, donor, before, after):
    """Fraction of the raw donor contrast recovered by changing one decoder input."""
    contrast = donor-source
    delta = after-before
    norm = np.sum(contrast**2, axis=-1)
    if np.any(norm < 1e-10):
        raise ValueError("Cannot measure transfer between identical envelopes")
    return np.sum(contrast*delta, axis=-1)/norm


@torch.inference_mode()
def group(codec, clips, midi):
    model, head, device = codec.model, codec.head, codec.device
    p, z, refs = [], [], []
    # Cut already-encoded units on Z block boundaries, preserving 160 ms of steady vowel.
    for raw, pre in clips:
        packet = codec.encode(raw)
        start = round((pre+len(raw))/(8*HOP))-4
        left, right = start*4*HOP, (start+8)*4*HOP
        if left < pre or right > len(raw):
            raise ValueError("Insufficient vowel interval")
        p.append(packet.frames[start*4:(start+8)*4])
        z.append(packet.z[start:start+8])
        refs.append(descriptor(raw[left:right]))
    p = torch.tensor(np.stack(p), device=device)
    z = torch.tensor(np.stack(z), device=device)
    refs = np.stack(refs)
    # Four alternatives for each of five vowels, excluding self.
    source = np.repeat(np.arange(5), 4)
    donor = (source+np.tile(np.arange(1, 5), 5)) % 5
    params = p[source]
    swapped = params.clone()
    swapped[..., 3:19] = p[donor, :, 3:19]
    inputs = model.sources(params, torch.Generator(device=device).manual_seed(421))
    measured = {}
    for name, a, code in [("original", params, z[source]), ("A", swapped, z[source]),
                          ("Z", params, z[donor]), ("AZ", swapped, z[donor])]:
        spec = sum(model.components(code, model.controls(a), *inputs))*model.scale
        base = model.synthesize(spec)
        tuned = head.render(model, spec, a, (midi-69)*100-a[..., 23:24], lock_phase=True)
        for stage, output in [("base", base), ("tuned", tuned)]:
            measured[stage, name] = np.stack([descriptor(x) for x in output.cpu().numpy()])
    result = {}
    for stage in ("base", "tuned"):
        before = measured[stage, "original"]
        for name in ("A", "Z", "AZ"):
            after = measured[stage, name]
            alpha = transfer(refs[source], refs[donor], before, after)
            result[f"{stage}_{name}"] = dict(projection=alpha.tolist(),
                                              movement_db=np.abs(after-before).mean(1).tolist())
    return result


def pitch_inputs(p, z, anchor):
    """Only the named decoder inputs vary across the five donor pitches."""
    fixed = p[anchor:anchor+1].expand_as(p)
    fixed_z = z[anchor:anchor+1].expand_as(z)
    spectral, pitch = fixed.clone(), fixed.clone()
    spectral[..., 3:19] = p[..., 3:19]
    pitch[..., 23:24] = p[..., 23:24]
    return {"fixed": (fixed, fixed_z), "A": (spectral, fixed_z), "Z": (fixed, z),
            "AZ": (spectral, z), "source_f0": (pitch, fixed_z), "all": (p, z)}


@torch.inference_mode()
def pitch_swaps(codec):
    """Synthetic within-filter intervention. Anchor pitch equals the target."""
    model, head, device = codec.model, codec.head, codec.device
    measurements = {}
    for peaks in PEAKS:
        for tilt in TILTS:
            for seed in SEEDS:
                packets = [codec.encode(fixture(f, peaks, tilt, seed)) for f in F0]
                p = torch.tensor(np.stack([r.frames for r in packets]), device=device)
                z = torch.tensor(np.stack([r.z for r in packets]), device=device)
                # Generate the same noise for every donor, including the fixed control.
                tones, noise = zip(*(model.sources(row[None], torch.Generator(device=device).manual_seed(421))
                                     for row in p))
                tones = torch.cat(tones)
                noise = noise[0].expand_as(tones)
                for i, target in enumerate(F0):
                    hz = np.arange(target, 4001, target)
                    cents = torch.full_like(p[..., 23:24], 1200*np.log2(target/440))
                    for name, (a, code) in pitch_inputs(p, z, i).items():
                        tone = tones if name in ("source_f0", "all") else tones[i:i+1].expand_as(tones)
                        spec = sum(model.components(code, model.controls(a), tone, noise))*model.scale
                        amp = head(features(spec, a), cents).clamp(-14, 4)
                        mid = amp.shape[1]//4
                        logs = np.median(amp[:, mid:-mid, :len(hz)].cpu().numpy(), axis=1)*20/np.log(10)
                        logs -= logs.mean(axis=1, keepdims=True)
                        wav = head.render(model, spec, a, cents-a[..., 23:24], lock_phase=True)
                        bands = np.stack([measure_lines(x, hz, bands=True) for x in wav.cpu().numpy()])
                        measurements.setdefault(name, []).append([logs.std(0).mean(), bands.std(0).mean()])
    result = {name: dict(zip(("amp_sd_db", "band_sd_db"), np.mean(rows, axis=0).tolist()))
              for name, rows in measurements.items()}
    if max(result["fixed"].values()) > .001:
        raise ValueError("Noise or batch position confounds the pitch swap")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new file outside the voicebank")
    report = json.loads(args.report.read_text(encoding="utf8"))
    profile = report["profile"]
    if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
        parser.error("Wrong models")
    torch.set_num_threads(4)
    codec = LocalCodec(args.base, report["device"], pitch_head=args.head)
    inventory = scan(args.bank)
    groups = {}
    for row in report["records"]:
        meta = row["source"]
        entry = resolve_entry(inventory, meta["alias"])
        path = args.bank/entry["wav"]
        if sha256(path) != meta["file_sha256"]:
            raise ValueError("Changed voicebank")
        raw = load_audio(path, start=meta["start"], stop=meta["stop"])
        groups.setdefault((row["layer"], row["ctx"]), {})[row["label"]] = raw, meta["pre"]
    results = {layer+":"+ctx: group(codec, [items[i] for i in range(5)], profile["layers_midi"][layer])
               for (layer, ctx), items in groups.items()}
    summary = {}
    for arm in next(iter(results.values())):
        alpha = np.concatenate([r[arm]["projection"] for r in results.values()])
        delta = np.concatenate([r[arm]["movement_db"] for r in results.values()])
        summary[arm] = dict(n=len(alpha), median_projection=float(np.median(alpha)),
                            positive=int((alpha>0).sum()), median_movement_db=float(np.median(delta)))
    swaps = pitch_swaps(codec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(report=sha256(args.report), summary=summary, groups=results, pitch_swaps=swaps), f,
                  ensure_ascii=False, allow_nan=False)
    print(summary, swaps)


if __name__ == "__main__":
    main()
