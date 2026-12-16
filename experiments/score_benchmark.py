"""Warm render from an editable pitch plan, including acoustic inference and host copy."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from utvocal import code_texture, high_grid, performance, registers, score_commands, techniques
from utvocal.dsp import HOP, SR
from utvocal.expression import Expression
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import read_ust


def timing(times):
    return dict(runs=len(times), p50=float(np.median(times)), p95=float(np.percentile(times, 95)),
                maximum=float(max(times)))


def track_phrase(audio):
    return track(audio, max_hz=1200.) if len(audio) >= SR//20 else np.empty(0)


def interiors(score, lead, curve, audio):
    """Use the full written notes, without trimming them to the predicted vowels."""
    if len(audio) != score.samples+lead or len(curve) != (len(audio)+HOP-1)//HOP:
        raise ValueError("Wrong output or pitch duration")
    hz = track_phrase(audio)
    centers = np.arange(len(hz))*(2*HOP)+SR//40
    target = np.interp(centers/HOP-.5, np.arange(len(curve)), curve)
    err = abs(1200.*np.log2(hz/440.)-target)
    report = {}
    for ms in (25, 80):
        pad = ms*(SR//1000)
        mask = np.zeros(len(hz), bool)
        for note in score.notes:
            mask |= (centers >= note.start+lead+pad) & (centers < note.end+lead-pad)
        selected = err[mask]
        report[str(ms)] = dict(frames=len(selected), detected=int(np.isfinite(selected).sum()),
                               within_50=int((selected <= 50.).sum()),
                               octaves=int((abs(selected-1200.) <= 50.).sum()))
    return report


@torch.inference_mode()
def run(a):
    def sync():
        if a.device == "cuda":
            torch.cuda.synchronize()

    def bench(callback):
        durations = []
        for i in range(a.runs+5):
            sync()
            start = perf_counter()
            y = callback()
            sync()
            if i >= 5:
                durations.append(1000.*(perf_counter()-start))
        return y, timing(durations)

    t0 = perf_counter()
    joint = a.joint_model is not None
    if joint:
        from utvocal.joint.render import Engine
        voice = Engine(a.joint_model, a.field, a.timing, a.tuner, a.profile, a.anchor, device=a.device)
    else:
        voice = performance.PairedVoice(a.frame, a.temporal, a.timing, a.tuner, a.device)
    codec = V2Codec(a.checkpoint, a.device)
    texture = code_texture.load(codec, a.texture, a.code_model)
    upper = code_texture.Upper.load(codec, a.upper_model) if a.upper_model else None
    high_grid.configure(codec, a.high_grid)
    profile = registers.load(a.profile) if a.profile and not joint else None
    score = read_ust(a.score)

    def precompute():
        if joint:
            return voice.preview(score)
        return score_commands.settings(score, voice.timing, voice.tuner,
                                       voice.proof["timing"], voice.proof["tuner"])

    state = precompute()
    lead = state["lead"]
    expr = Expression.load(a.expressions, score, lead) if a.expressions else None
    prompts = techniques.from_args(a, score, lead)
    sync()
    ready = perf_counter()-t0
    replay, tune = bench(precompute)
    if replay != state:
        raise ValueError("Timing or pitch preview changed")

    def render(settings=state, *, cues=prompts):
        # Deliberately recompute timing, phoneme features, acoustic inference,
        # voice adaptation and PCM every time. No finished-frame or audio cache.
        result = voice.prepare(score, settings) if joint else score_commands.with_settings(voice, score, settings)
        if profile is not None:
            result = registers.adapt(profile, voice, result, score)
        return performance.synthesize(codec, result, kind=texture, expression=expr, techniques=cues, upper=upper)

    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    y, times = bench(render)
    gpu = torch.cuda.max_memory_allocated() if a.device == "cuda" else None
    if not np.any(y) or not np.isfinite(y).all() or not np.array_equal(y, render()):
        raise ValueError("Silent, nonfinite, or nondeterministic render")
    curve = np.asarray(state["cents_from_A4"])
    metrics = interiors(score, lead, curve, y)
    last = score.notes[-1]
    change = curve.copy()
    change[(np.arange(len(curve))+.5)*HOP >= lead+last.start] += 100.
    alt = render(dict(state, cents_from_A4=change.tolist()))
    # Protect 30 ms around the edit because STFT and frame interpolation
    # straddle the boundary. Report the actual first affected sample too.
    anchor = lead+last.start
    changed = np.flatnonzero(alt != y)
    if len(changed) and changed[0] < max(0, anchor-int(.030*SR)):
        raise ValueError("Unexpected nonlocal pitch edit")
    low = track_phrase(y)
    delta = 1200.*np.log2(track_phrase(alt)/low)
    centers = np.arange(len(low))*(2*HOP)+SR//40
    mask = (centers > anchor+.05*SR) & (centers < lead+last.end-.05*SR)
    valid = delta[mask & np.isfinite(delta)]
    edit = dict(requested_cents=100., first_change_samples=int(changed[0])-anchor if len(changed) else None,
                total=int(mask.sum()), measured=len(valid),
                median_cents=float(np.median(valid)) if len(valid) else None)
    source = {k:sha256(v) for k, v in vars(a).items() if isinstance(v, Path) and k != "out"}
    report = dict(setup_s=ready, tuner_ms=tune, latency_ms=times, samples=len(y), pre_roll=lead,
                  seconds=len(y)/SR, rtf_p95=times["p95"]*SR/(1000*len(y)), pitch=metrics,
                  edit=edit, peak=float(abs(y).max()), gpu_allocated=gpu, texture=a.texture, device=a.device,
                  grid=a.high_grid, torch=str(torch.__version__), threads=torch.get_num_threads(), inputs=source)
    report["acoustic"] = "joint" if joint else "paired"
    if joint:
        report["anchor"] = voice.anchor
    if prompts is not None:
        baseline = render(cues=None)
        report["without_techniques"] = interiors(score, lead, curve, baseline)
        report["relative_change"] = float(np.linalg.norm(y-baseline)/max(1.e-12, np.linalg.norm(baseline)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, default=Path("examples/sora.ust"))
    for name in ("timing", "tuner", "checkpoint", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--frame", type=Path)
    group.add_argument("--joint-model", type=Path)
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--field", type=Path)
    parser.add_argument("--anchor", choices=("none", "soft", "center", "mean50", "mean75", "mean100"))
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--expressions", type=Path)
    score_commands.add_texture(parser)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    score_commands.add_grid(parser)
    score_commands.add_techniques(parser)
    args = parser.parse_args()
    if (bool(args.frame) != bool(args.temporal) or bool(args.joint_model) != bool(args.field)
            or args.anchor and not args.joint_model):
        parser.error("Use --frame and --temporal, or --joint-model and --field with an optional --anchor")
    if args.out.exists() or args.out.suffix.lower() != ".json" or min(args.runs, args.threads) < 1:
        parser.error("Supply a fresh report path and positive runs and threads")
    torch.set_num_threads(args.threads)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
    print(args.device, result["samples"], result["latency_ms"], result["pitch"], result["edit"])
