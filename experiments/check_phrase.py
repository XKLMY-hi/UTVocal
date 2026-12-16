"""Offline end-to-end UST experiment. Keep all inputs and results private."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

from experiments.check_pitch import track
from utvocal.dsp import HOP, SR
from utvocal.expression import Expression
from utvocal.inference import open_codec
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.score import read_ust
from utvocal.tuning import Tuner


def measure(phrase, audio):
    """Count missed frames as failures in note interiors, separately report all detections."""
    if len(audio) != phrase.samples or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Invalid output")
    cents = 1200*np.log2(track(audio)/440)
    t = np.arange(len(cents))*2*HOP + SR//40
    target = np.interp(t/HOP-.5, np.arange(len(phrase.pitch)), phrase.pitch)
    error = abs(cents-target)
    notes = []
    for unit in phrase.units:
        start = phrase.lead + unit.note.start
        end = phrase.lead + unit.end
        valid = (t >= start+.025*SR) & (t < end-.025*SR)
        local = error[valid]
        found = local[np.isfinite(local)]
        notes.append(dict(**asdict(unit.note), alias=unit.entry["alias"],
                          render_start=phrase.lead+unit.start, render_end=end,
                          frames=len(local), detected=len(found), within_50=int((local <= 50).sum()),
                          median_abs_cents=float(np.median(found)) if len(found) else None))
    totals = {k: sum(n[k] for n in notes) for k in ("frames", "detected", "within_50")}
    return dict(notes=notes, interior=totals, all_detected=int(np.isfinite(error).sum()),
                all_within_50=int((error <= 50).sum()), peak=float(abs(audio).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--score", type=Path, default=Path("examples/sora.ust"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pitch-head", type=Path, help="Required for V1")
    parser.add_argument("--tuner", type=Path, help="Optional offline score-to-pitch model")
    parser.add_argument("--expected-pitch", type=Path, help="Verify the JSON exported by 'utvocal plan'")
    parser.add_argument("--mode", choices=("auto","mixed"), default="auto")
    parser.add_argument("--retune-upper",action="store_true")
    from utvocal.score_commands import add_grid, add_techniques
    add_grid(parser)
    add_techniques(parser)
    parser.add_argument("--expressions",type=Path)
    parser.add_argument("--sample-index",type=Path)
    parser.add_argument("--metrics-only", action="store_true", help="Write only the JSON report")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1 or args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use positive runs and a new result directory outside the bank")
    torch.set_num_threads(4)
    start = time.perf_counter()
    score = read_ust(args.score)
    codec = open_codec(args.checkpoint,args.device,pitch_head=args.pitch_head,mode=args.mode,
                       retune_upper=args.retune_upper)
    if args.high_grid != "point":
        from utvocal.high_grid import configure
        configure(codec, args.high_grid)
    renderer = PhraseRenderer(args.bank,codec,args.cache,sample_index=args.sample_index)
    tuner = Tuner.load(args.tuner) if args.tuner else None
    phrase = renderer.prepare(score, tuner=tuner)
    expression = Expression.load(args.expressions,score,phrase.lead) if args.expressions else None
    from utvocal.techniques import from_args
    effects = from_args(args, score, phrase.lead)
    if args.device == "cuda":
        torch.cuda.synchronize()
    report = dict(device=args.device, torch=str(torch.__version__), samples=phrase.samples,
                  leading_samples=phrase.lead, setup_s=time.perf_counter()-start,
                  cached=renderer.cache_hits, score=sha256(args.score), base=codec.checkpoint,
                  tuner=sha256(args.tuner) if args.tuner else None, mode=args.mode,retune_upper=args.retune_upper,
                  high_grid=args.high_grid,
                  expressions=sha256(args.expressions) if args.expressions else None,
                  techniques=sha256(args.techniques) if args.techniques else None,
                  singer_prior=sha256(args.singer_prior) if args.singer_prior else None,
                  rough_model=sha256(args.rough_model) if args.rough_model else None,
                  sample_index=sha256(args.sample_index) if args.sample_index else None,
                  head=sha256(args.pitch_head) if args.pitch_head else None,
                  source_hashes={str(p.relative_to(renderer.bank)):v
                                                             for p,v in renderer.files.items()})
    if args.expected_pitch:
        expected = np.asarray(json.loads(args.expected_pitch.read_text(encoding="utf8")),np.float32)
        np.testing.assert_allclose(phrase.pitch,expected,atol=.001,rtol=0.)
        report["plan_sha256"] = sha256(args.expected_pitch)
    if tuner:
        tuning_times = []
        for i in range(5+args.runs):
            start = time.perf_counter()
            predicted = tuner.predict(phrase.units,score.samples,phrase.lead)
            elapsed = 1000*(time.perf_counter()-start)
            np.testing.assert_array_equal(predicted,phrase.pitch)
            if i>=5:
                tuning_times.append(elapsed)
        report["tuning_ms"] = dict(runs=len(tuning_times),p50=float(np.median(tuning_times)),
                                   p95=float(np.percentile(tuning_times,95)),max=max(tuning_times))
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(5+args.runs):
        start = time.perf_counter()
        audio = renderer.render(phrase,expression=expression,techniques=effects)
        elapsed = (time.perf_counter()-start)*1000
        if i >= 5:
            times.append(elapsed)
    if not np.array_equal(audio,renderer.render(phrase,phrase.pitch.copy(),expression=expression,techniques=effects)):
        raise RuntimeError("Reapplying the same absolute pitch changed the result")
    report["latency_ms"] = dict(runs=len(times), p50=float(np.median(times)),
                                p95=float(np.percentile(times, 95)), max=max(times))
    if args.device == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["quality"] = measure(phrase, audio)

    # A controlled +100 cent replacement on the last note only.
    edited = phrase.pitch.copy()
    last = phrase.units[-1]
    frame = int(np.ceil((last.note.start+phrase.lead)/HOP-.5))
    edited[frame:] += 100.
    changed = renderer.render(phrase,edited,expression=expression,techniques=effects)
    before = (last.start+phrase.lead)
    if not np.array_equal(audio[:before], changed[:before]):
        raise RuntimeError("The edit changed preceding units")
    original_hz = track(audio)
    t = np.arange(len(original_hz))*2*HOP + SR//40
    diff = 1200*np.log2(track(changed)/original_hz)
    region = (t > phrase.lead+last.note.start+.05*SR) & (t < phrase.lead+last.end-.05*SR)
    usable = diff[region & np.isfinite(diff)]
    report["edit"] = dict(frames=len(usable), median_cents=float(np.median(usable)) if len(usable) else None)
    args.out.mkdir(parents=True)
    if not args.metrics_only:
        for name, signal, pitch in [("sora", audio, phrase.pitch), ("edited", changed, edited)]:
            sf.write(args.out/(name+".wav"), signal, SR, subtype="FLOAT")
            (args.out/(name+".json")).write_text(json.dumps(pitch.tolist()), encoding="utf8")
    (args.out/"report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                                   indent=2), encoding="utf8")
    print(args.device, "setup", report["setup_s"], "cached", report["cached"],
          report["latency_ms"], report["quality"]["interior"], report["edit"])


if __name__ == "__main__":
    main()
