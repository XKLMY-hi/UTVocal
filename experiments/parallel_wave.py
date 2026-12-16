"""Remeasure paired vowel responses on 240 ms crops of predicted score controls."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import acoustic_diagnostics as diag, jsut_pairs as study, parallel_identity as task
from experiments.check_pitch import track
from utvocal import analysis_v2 as ac, performance as perf, singer_prior as sp
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.timbre import centered


MARGIN = 16
FRAMES = 3*MARGIN
SYSTEMS = ("warp4", "scalar4", "scalar5")


def context(positions, length):
    if (positions.ndim != 2 or positions.shape[1] != MARGIN or not len(positions)
            or positions.min() < 0 or positions.max() >= length or not (np.diff(positions, axis=1) == 1).all()):
        raise ValueError("Expected 16 adjacent control frames per nucleus")
    return (positions[:, :1]+np.arange(-MARGIN, 2*MARGIN)).clip(0, length-1)


def analyze(audio, target):
    n = len(audio)
    if (audio.shape != (n, FRAMES*HOP) or target.shape != (n, FRAMES) or not n
            or not np.isfinite(audio).all() or not np.isfinite(target).all()):
        raise ValueError("Mismatched 240 ms wave windows")
    # The analysis and independent F0 windows sit wholly inside each crop.
    # Concatenation reduces setup overhead without sharing the center audio.
    x = audio.reshape(-1)
    p = ac.analyze(x, version=ac.REFINED).reshape(n, FRAMES, -1)[:, MARGIN:2*MARGIN]
    valid = (p[..., ac.STRENGTH].mean(-1) >= .5) & (p[..., ac.LEVEL].mean(-1) >= np.log(.008)/5)
    actual = track(x, max_hz=1200.)
    times = np.arange(len(actual))*2+5  # 5 ms hops, starting at 25 ms
    inside = (times%FRAMES >= MARGIN) & (times%FRAMES < 2*MARGIN)
    indices = times[inside]
    values = target.reshape(-1)
    nominal = .5*(values[indices-1]+values[indices])
    err = abs(1200.*np.log2(actual[inside]/440.)-nominal).reshape(n, -1)
    return centered(p[..., ac.ENV].mean(1)), valid, (err <= 50.).mean(1), (abs(err-1200.) <= 50.).mean(1)


@torch.inference_mode()
def remeasure(codec, pred, ctx, *, batch=12):
    out = []
    for start in range(0, len(ctx), batch):
        ix = ctx[start:start+batch]
        p = torch.tensor(pred.controls[ix], device=codec.device, dtype=torch.float32)
        target = pred.plan.pitch[ix]
        f0 = torch.tensor(target, device=codec.device, dtype=torch.float32)[..., None]
        # Identical stochastic excitation for each crop and treatment. No
        # waveform, reference phase, real pitch, or measured Z at inference.
        spec = perf.residual(codec, p, "noise", 421)
        y = codec.render(spec, p, f0, None, None).cpu().numpy()
        out.append(analyze(y, target))
    return tuple(np.concatenate(a, axis=0) for a in zip(*out, strict=True))


def evaluate(voice, codec, profiles, gallery, a, b):
    pred = task.predict(voice, a)
    candidates = [g for g in task.paired(a, b) if g.difference <= 50.]
    rows, idx = task.windows(pred.plan, candidates)
    labels = np.array([r.label for r in rows])
    midi = np.array([r.pitch for r in rows])
    target = centered(np.stack([[r.sources[s].envelope for r in rows] for s in (0, 1)]))
    ctx = context(idx, len(pred.plan.on))
    measures = {}
    baseline = remeasure(codec, pred, ctx)
    for key in ("bare", *profiles):
        trials = [[baseline, baseline]] if key == "bare" else [
            [remeasure(codec, q.apply(voice, pred), ctx) for q in pair] for pair in profiles[key]]
        responses, active, hit, octave = [np.array([[p[i] for p in t] for t in trials]) for i in range(4)]
        results = task.comparison(target, responses)
        results["jsut_vowel"] = task.vowels(gallery, responses[:, 1], labels, midi, active[:, 1])
        results["jsut_real_vowel"] = task.vowels(gallery, target[1:2], labels, midi, True)
        results["active"] = active[:, 1].mean(0)
        results["within_50"] = hit[:, 1].mean(0)
        results["octave"] = octave[:, 1].mean(0)
        measures[key] = results
        print(a.key, key, len(rows), round(results["jsut_db"].mean(), 3),
              round(results["jsut_vowel"].mean(), 4), flush=True)
    return task.summarize(measures, labels, np.ones(len(labels), dtype=bool))


def run(a):
    voice = perf.PairedVoice(a.frame, a.temporal, a.timing, a.tuner, a.device)
    codec = V2Codec(a.checkpoint, a.device)
    prior = sp.SingerPrior.load(a.singer_prior)[0]
    if (voice.proof["panel"] != sha256(a.scores/"index.json") or codec.analysis != ac.REFINED
            or codec.model.config.synthesis != "anchored"):
        raise ValueError("Use matching score priors and a V2.1 codec")
    train = list(study.read(a.data, a.scores, "train"))
    support = [q for x, y, _ in train for q in task.paired(x, y)]
    sets = task.sample_support(support, a.repeats)
    profiles = task.profiles(voice, sets, modes=SYSTEMS, prior=prior)
    gallery = diag.Gallery([s for _, s, _ in train])
    known = {r.source for q in support for r in q.sources}
    results = {}
    for source, other, _ in study.read(a.data, a.scores, a.split):
        if source.source in known or other.source in known:
            raise ValueError("Support/query overlap")
        results[source.key] = evaluate(voice, codec, profiles, gallery, source, other)
    return dict(script=sha256(Path(__file__)), task=sha256(Path(task.__file__)), split=a.split,
                credit=study.CREDIT, inputs=sha256(a.data/"index.json"), models=voice.models,
                calibration=sha256(Path(task.vp.__file__)), prior=sha256(a.singer_prior),
                tuning=voice.proof["tuner"], timing=voice.proof["timing"], repeats=a.repeats,
                selections=[[[g.key, g.note] for g in trial] for trial in sets],
                texture="noise", codec=codec.checkpoint, device=a.device,
                summary=task.macro(results), songs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scores", "frame", "temporal", "tuner", "timing", "out", "checkpoint", "singer-prior"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if (args.repeats < 1 or args.out.exists()
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.scores))):
        parser.error("Use a fresh report path outside the inputs and positive repeats")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
