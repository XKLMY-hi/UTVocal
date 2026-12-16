"""Check frozen NIT timing and tuning on the same written scores sung by a second singer."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import fit_attacks as attack, jsut_pairs as jsut, performance_data as pd
from experiments import prepare_pitch as prep, tune_pitch
from utvocal import articulation, tuning
from utvocal.provenance import sha256


def contrast(a, b):
    """Use exactly the same notated units. No estimation needs either label stream."""
    if not a or len(a) != len(b):
        raise ValueError("Expected matching, nonempty song sets")
    details = {}
    for x, y in zip(a, b, strict=True):
        if x.items != y.items or x.key != y.key or x.key in details:
            raise ValueError("Song or score mismatch")
        d = y.residual_ms()-x.residual_ms()
        bias = np.median(d, axis=0)
        details[x.key] = dict(n=len(x.items), mean_abs_ms=float(abs(d).mean()),
                              centered_ms=float(abs(d-bias).mean()), onset_bias_ms=float(bias[0]),
                              vowel_bias_ms=float(bias[1]))
    fields = ("mean_abs_ms", "centered_ms", "onset_bias_ms", "vowel_bias_ms")
    return dict(summary={k:float(np.mean([r[k] for r in details.values()])) for k in fields}, songs=details)


def evaluate(records, ref, context, tuner):
    n, j, pitch = zip(*records, strict=True)
    base = list(map(attack.attacks, n))
    other = list(map(attack.attacks, j))
    # Input lyrics and melody always come from the written score. Measured
    # boundaries and real F0 only appear in evaluation targets.
    pitch_cases = [tune_pitch.song(src.key, prep.notes(src.phones), f, target.samples, prep.onsets(src.phones))
                   for src, target, f in zip(n, j, pitch, strict=True)]
    return dict(notes=contrast(base, other), timing=attack.evaluate(other, ref, context),
                tuning=tune_pitch.evaluate(pitch_cases, {"learned":tuner}))


def run(a):
    model = tuning.Tuner.load(a.tuner)
    context = articulation.Timing.load(a.timing)
    proof = json.loads(a.timing.read_text(encoding="utf8"))["provenance"]
    if (model.provenance["splits"] != pd.split() or proof["splits"] != pd.split()
            or proof["panel"] != sha256(a.scores/"index.json")
            or model.provenance["features"] != sha256(Path(tuning.__file__))):
        raise ValueError("Do not mix timing and tuning studies")
    result, all_rows = {}, []
    for part in pd.split():
        rows = list(jsut.read(a.data, a.scores, part))
        result[part] = evaluate(rows, proof["medians"], context, model)
        all_rows.extend(rows)
    result["all"] = evaluate(all_rows, proof["medians"], context, model)
    return dict(inputs={k:sha256(p) for k, p in dict(timing=a.timing, tuner=a.tuner,
                songs=a.data/"index.json", scores=a.scores/"index.json", script=Path(__file__)).items()},
                credit=jsut.CREDIT, score_groups=jsut.keys(), results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scores", "tuner", "timing", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.scores)):
        parser.error("Use a fresh report outside the inputs")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    for key, part in report["results"].items():
        print(key, part["timing"]["n"], part["tuning"]["songs"], part["tuning"]["notated"])
        print({k:round(v["mean_ms"], 2) for k, v in part["timing"]["summary"].items()})
        print({k:round(v["all"]["mean_abs"], 2) for k, v in part["tuning"]["summary"].items()})
