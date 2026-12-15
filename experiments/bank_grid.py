"""Upper-register vowel failures after generating CVs from four or five references.

Only use the development panel. Compare the geometric loss on measured CV
shapes, sampling loss on model controls and the resulting waveform separately.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import bank_transfer as bt, sparse_carrier
from utvocal import high_grid as hp
from experiments.check_acoustic import measure_pitch
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.timbre import centered


RULES = ("point", "project", "joint", "gentle", "all")
FREQ = np.asarray(ac.KNOTS)


def sampled(shape, hz):
    """Ideal point sampling and reconstruction at the exact harmonic frequencies.

    Includes the blind region below F0. Omits crossover, residual noise, frame
    modulation and the short-window pitch analyzer's imperfections.
    """
    if not np.isfinite(hz) or not 50 <= hz <= 1200:
        raise ValueError("Invalid grid for a high-vowel probe")
    grid = np.arange(1, int(np.ceil(FREQ[-1]/hz))+1)*hz
    amplitudes = np.interp(grid, FREQ, centered(shape))
    return centered(np.interp(FREQ, grid, amplitudes))


def details(scores):
    out = bt.summarize([r for _, r in scores])
    out["miss"] = dict(Counter(v for v, r in scores if not r["match"]))
    return out


def run(args):
    voice = perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner, args.device)
    codec = V2Codec(args.checkpoint, args.device)
    codec.model.carrier = sparse_carrier.SparseCarrier(codec.model.carrier.anchored).to(codec.device).eval()
    design = json.loads(bt.PROFILE.read_text(encoding="utf8"))["layers_midi"]
    layers = list(bt.layers(args.tyc, "- ", design, "ksnm"))
    layers.extend(bt.layers(args.cv, "", {"":65}, "ksnm"))
    original = json.loads(args.baseline.read_text(encoding="utf8"))
    if (original["panel"] != "ksnm" or tuple(original["models"]) != voice.models
            or original["checkpoint"] != codec.checkpoint or original["device"] != args.device
            or original["inventory"] != {s.key:s.inventory for s in layers}
            or original["texture"] != "noise" or original["threads"] != torch.get_num_threads()):
        raise ValueError("Require the same development files, priors and device as the reference")
    styles = {s.key:s for s in layers if s.midi == 67}
    contexts = [k for k in bt.GROUPS["ksnm"] if k != "V"]
    if any(any(t is None for t in s.targets.values()) for s in layers):
        raise ValueError("All 180 real CV observations are required")
    cases = []
    for group in layers:
        bank = bt.profiles(voice, group)
        for v in bt.VOWELS:
            p, starts = bt.prediction(voice, group.midi, "ksnm", v)
            for arm, alt in bt.conditions(voice, p, bank, v):
                if arm not in ("warp4", "warp5"):
                    continue
                raw = bt.observe(alt.controls, starts)
                for shift in args.shifts:
                    keys = {}
                    edited = alt.with_pitch(alt.plan.pitch+shift)
                    for rule in args.rules:
                        codec.model.carrier.rule = rule
                        y = perf.synthesize(codec, edited)
                        spec = ac.analyze(y, version=ac.REFINED)
                        keys[rule] = bt.observe(spec, starts, measure_pitch(y, edited.plan))
                    for i, (role, start) in enumerate(zip(contexts, starts, strict=True)):
                        j = start//HOP+bt.METER["start"]
                        hz = 440.*2**(float(np.mean(edited.plan.pitch[j:j+bt.METER["frames"]]))/1200.)
                        real = group.targets[role, v]
                        base = dict(shape=sampled(real.envelope, hz), valid=True)
                        ideal = dict(shape=sampled(raw[i]["shape"], hz), valid=raw[i]["valid"])
                        shapes = dict(reference=base, control=raw[i], geometric=ideal)
                        shapes.update({k:data[i] for k, data in keys.items()})
                        scores = {key:bt.judge(x, group, role, v, styles) for key, x in shapes.items()}
                        cases.append(dict(layer=group.key, role=role, vowel=v, arm=arm, shift=shift,
                                          hz=hz, scores=scores))
        print("processed", group.key, len(cases), flush=True)

    result = {}
    for arm in ("warp4", "warp5"):
        for shift in args.shifts:
            subset = [r for r in cases if r["arm"] == arm and r["shift"] == shift]
            if len(subset) != 180:
                raise ValueError("Incomplete panel")
            summary = {}
            for key in subset[0]["scores"]:
                d = details([(r["vowel"], r["scores"][key]) for r in subset])
                a = [r["scores"]["point"]["match"] for r in subset]
                b = [r["scores"][key]["match"] for r in subset]
                d["gained"] = sum(q and not p for p, q in zip(a, b))
                d["lost"] = sum(p and not q for p, q in zip(a, b))
                summary[key] = d
            name = f"{arm}/{shift}"
            if name in original["summary"]["all"]:
                prev = original["summary"]["all"][name]
                if any(summary["point"][k] != prev[k] for k in prev):
                    raise ValueError("Point rule failed to reproduce the archived controls")
            result[name] = summary
    return dict(summary=result, cases=cases, panel="ksnm", baseline=sha256(args.baseline),
                models=voice.models, checkpoint=codec.checkpoint, device=args.device,
                script=sha256(Path(__file__)), sampling=sha256(Path(hp.__file__)),
                measure=sha256(Path(bt.__file__)), carrier=sha256(Path(sparse_carrier.__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("frame", "temporal", "timing", "tuner", "tyc", "cv", "checkpoint", "baseline", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--rules", nargs="+", choices=RULES, default=RULES)
    parser.add_argument("--shifts", nargs="+", type=int, choices=(0, 400, 700, 1200), default=[1200])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = parser.parse_args()
    if (a.out.exists() or a.out.suffix.lower() != ".json" or "point" not in a.rules
            or any(len(set(x)) != len(x) for x in (a.rules, a.shifts))
            or any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.tyc, a.cv))):
        parser.error("Use a new report outside the banks and distinct arms including point")
    torch.set_num_threads(1)
    report = run(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    for name, grid in report["summary"].items():
        for rule, row in grid.items():
            print(name, rule, row["match"]["correct"], round(row["mae_db"], 3), row["miss"])
