"""Waveform-level pitch, envelope and stability diagnostics. Writes no audio."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.compare_numeric import compare, index_cases
from experiments.factorial_pitch import (F0, PEAKS, SEEDS, TILTS, analyze_group, centered,
                                         fixture, measure_lines, response)
from experiments.numeric_audit import PROFILE, aggregate, calibrate, evaluate
from experiments.verify_extremes import difference_pitch
from utvocal.analysis_v2 import ENV, PITCH
from utvocal.dsp import HOP, SR
from utvocal.phrase import PhraseRenderer
from utvocal.runtime_v2 import V2Codec


@torch.inference_mode()
def controlled(codec):
    """Repeat the V1 source-target factorial. Also isolate latent and envelope swaps."""
    model = codec.model
    matrices = {f:defaultdict(list) for f in F0}
    hits = defaultdict(int)
    for peaks in PEAKS:
        for tilt in TILTS:
            for seed in SEEDS:
                packets = [codec.encode(fixture(f, peaks, tilt, seed)) for f in F0]
                pairs = [codec.tensors(packet) for packet in packets]
                p, z = (torch.cat(parts) for parts in zip(*pairs))
                q = torch.cat([codec.quadrature(a) for a in packets]) if packets[0].angles is not None else None
                noise = torch.randn(1, p.shape[1]*HOP, device=codec.device,
                                    generator=torch.Generator(device=codec.device).manual_seed(421))
                noise = noise.expand(len(p), -1)
                full = model.residual(z, p, noise)
                for i, target in enumerate(F0):
                    group = matrices[target]
                    hz = np.arange(target, 4001, target)
                    truth = centered(response(hz, peaks, tilt))
                    group["truth"].extend([truth]*len(F0))
                    cents = torch.full_like(p[..., :1], 1200*np.log2(target/440))
                    fixed = p[i:i+1].expand_as(p)
                    env = fixed.clone()
                    env[..., ENV] = p[..., ENV]
                    source_pitch = fixed.clone()
                    source_pitch[..., PITCH] = p[..., PITCH]
                    fixed_z = z[i:i+1].expand_as(z)
                    # Same ordered donors and phase seed, the target is the anchor.
                    static_q = q[i:i+1].expand_as(q) if q is not None else None
                    variants = [("all", p, z, q), ("only_Z", fixed, z, static_q),
                                ("only_A_env", env, fixed_z, static_q),
                                ("only_source_F0", source_pitch, fixed_z, static_q),
                                ("control", fixed, fixed_z, static_q)]
                    if q is not None:
                        variants.append(("only_phase", fixed, fixed_z, q))
                    for key, params, code, angle in variants:
                        res = full if key == "all" else model.residual(code, params, noise)
                        audio = model.render(res, params, cents, angle).cpu().numpy()
                        for x in audio:
                            group[key].append(measure_lines(x, hz, bands=True))
                            if key == "all":
                                est = track(x, max_hz=1200)
                                hits["frames"] += len(est)
                                hits["within_50"] += int((abs(1200*np.log2(est/target)) <= 50).sum())
    by_target = {}
    for f, rows in matrices.items():
        cubes = {k:np.reshape(v, (len(PEAKS), len(TILTS), len(SEEDS), len(F0), -1))
                 for k,v in rows.items()}
        hz = np.arange(f, 4001, f)
        by_target[f] = {k:analyze_group(v, cubes["truth"], hz) for k,v in cubes.items()}
    mean = {k:{name:float(np.mean([r[k][name] for r in by_target.values()])) for name in fields}
            for k,fields in by_target[F0[0]].items()}
    if max(mean[k]["source_sd_db"] for k in ("control", "only_source_F0")) > .001:
        raise ValueError("Fixed controls changed or source pitch leaked into synthesis")
    return dict(mean=mean, by_target=by_target, hits=hits)


def trajectory_stats(wave, target):
    results = {}
    for label, f0 in [("xcorr", track(wave, max_hz=1200)), ("difference", difference_pitch(wave))]:
        times = np.arange(len(f0))*2*HOP+SR//40
        truth = np.interp(times/HOP-.5, np.arange(len(target)), target)
        error = abs(1200*np.log2(f0/440)-truth)
        finite = error[np.isfinite(error)]
        results[label] = dict(frames=len(error), detected=len(finite), hits=int((error <= 50).sum()),
                              median_cents=float(np.median(finite)) if len(finite) else None,
                              p95_cents=float(np.percentile(finite, 95)) if len(finite) else None)
    return results


def dynamics(codec):
    t = np.arange(SR*2)/SR
    x = .19*np.sin(t*440*np.pi)+.14*np.sin(t*880*np.pi)+.09*np.sin(t*1320*np.pi)
    packet = codec.encode(x)
    centers = (np.arange(len(packet.frames))+.5)*HOP/SR
    curves = {"sweep":-1050+2100*centers/2, "vibrato":52*np.sin(centers*5.35*2*np.pi),
              "jumps":np.choose((centers*2).astype(int), [-700, 680, -840, 870]),
              "glissando":850*np.tanh(6*(centers-1))}
    output = {}
    for name, shift in curves.items():
        wave = codec.decode(packet, shift_cents=shift)
        commanded = packet.frames[:, PITCH]+shift
        # Matched ideal control separates meter limits from decoder errors at transitions.
        hz = 440*2**(np.interp(t, centers, commanded)/1200)
        ideal = .25*np.sin(np.cumsum(hz)*2*np.pi/SR)
        output[name] = dict(decoded=trajectory_stats(wave, commanded),
                            ideal=trajectory_stats(ideal, commanded), peak=float(abs(wave).max()))
    y = codec.decode(codec.encode(np.pad(x[:SR//2], SR//4)))
    rests = np.r_[y[:SR//5], y[-SR//5:]]
    output["silence_rms"] = float(np.sqrt((rests*rests).mean()))
    return output


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def full_matrix(codec, baseline, bank, out):
    ref = json.loads(baseline.read_text(encoding="utf8"))
    index_cases(ref)
    if ref["protocol"] != json.loads(PROFILE.read_text(encoding="utf8")):
        raise ValueError("Expected frozen V1 matrix")
    profile = dict(ref["protocol"], name="tyc_v2", base_sha256=codec.checkpoint, head_sha256=None)
    renderer = PhraseRenderer(bank, codec)
    result = evaluate(renderer, profile)
    result.update(protocol=profile, window="note_start_v1", device=str(codec.device),
                  torch=str(torch.__version__), numpy=np.__version__, calibration=calibrate(profile))
    summary = aggregate(result)
    diff = compare(ref, result)
    save(out/"report.json", result)
    save(out/"summary.json", summary)
    save(out/"paired.json", diff)
    print(summary["overall"], summary["reconstruction"], summary["retrieval_correct"], diff["overall"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/numeric/v1/report.json"))
    parser.add_argument("--matrix", action="store_true", help="Also run the local 4320-case V1 protocol")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Choose a new output directory outside the bank")
    torch.set_num_threads(4)
    codec = V2Codec(args.checkpoint, args.device)
    args.out.mkdir(parents=True)
    result = dict(checkpoint=codec.checkpoint, step=codec.step, device=args.device, torch=str(torch.__version__),
                  analytic=controlled(codec), trajectories=dynamics(codec))
    save(args.out/"controls.json", result)
    print(result["analytic"]["mean"], result["analytic"]["hits"], flush=True)
    if args.matrix:
        full_matrix(codec, args.baseline, args.bank, args.out)
