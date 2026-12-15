"""Predict unobserved vowels from all one-to-four-vowel masks of a single register."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import missing_vowel as mv, timbre_match as tm
from utvocal.provenance import sha256
from utvocal.timbre import centered
from utvocal.vowel_prior import VOWELS, VowelPrior


METHODS = ("population", "fixed", "pooled", "ridge")


def predict(model, support, count, method):
    """Return [mask, singer, source register, requested register, vowel, component]."""
    out = []
    for v in VOWELS:
        slots = []
        for keep in combinations(VOWELS.replace(v, ""), count):
            ix = [VOWELS.index(k) for k in keep]
            slots.append(model.predict(support[:, :, None, ix, :], "".join(keep),
                                       model.midi[:, None], v, model.midi, method=method))
        out.append(np.stack(slots))
    return np.stack(out, axis=-2)


def score(prediction, truth):
    """One row per singer. Only the evaluation step reads the scale recordings."""
    r, q = np.where(~np.eye(len(truth[0]), dtype=bool))
    per_voice = defaultdict(list)
    db = 100/np.log(10)
    for x in prediction:
        for k, y in mv.scores(x, truth).items():
            per_voice[k].append(y[:, r, q].mean(axis=(1, 2)))
        # Full factorial for sensitivity: keep destination and support mask
        # fixed while sweeping *all* sources, including the matching register.
        centered_x = centered(x)
        source = centered_x.std(1).mean(axis=(1, 2, 3))*db
        crowd = centered_x.std(0).mean()*db
        per_voice["source_sd_db"].append(source)
        per_voice["gallery_sd_db"].append(np.repeat(crowd, len(x)))
    return {k:np.mean(values, axis=0) for k, values in per_voice.items()}


def summarize(records, names):
    by_singer = {names[i]:{k:float(np.mean(v)) for k, v in metrics.items()}
                 for i, metrics in records.items()}
    macro = {k:float(np.mean([s[k] for s in by_singer.values()]))
             for k in by_singer[names[0]]}
    return dict(by_singer=by_singer, validation=by_singer[names[0]], macro=macro)


def study(rows, panel):
    names, notes = tm.design(panel)
    data, _, n = tm.build(rows, names, notes)
    if (tm.VOWELS != VOWELS or len(names) != 7 or names[0] not in tm.VALID
            or set(names[1:]) & tm.VALID):
        raise ValueError("Wrong role assignment or vowel order")
    totals = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    gains = []
    for extra in combinations(range(1, 7), 3):
        gallery = [0, *extra]
        calibrators = sorted(set(range(7))-set(gallery))
        model = VowelPrior(notes, data[0, calibrators])
        gains.append([model.gain(m) for m in range(1, 5)])
        for count in range(1, 5):
            for key in METHODS:
                pred = predict(model, data[0, gallery], count, key)
                metrics = score(pred, data[1, gallery])
                for j, singer in enumerate(gallery):
                    for k, values in metrics.items():
                        totals[count, key][singer][k].append(values[j])
    groups = {str(nv):{k:summarize(totals[nv, k], names) for k in METHODS}
              for nv in range(1, 5)}
    return dict(singers=names, midi=notes, recordings=n, gains=gains, summary=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report")
    info = json.loads(args.input.read_text(encoding="utf8"))
    result = dict(credit=info["credit"], input_sha256=sha256(args.input), panels={})
    for panel in tm.PANELS:
        out = study(info["rows"], panel)
        result["panels"][panel] = out
        print(panel, "calibrated gains", np.round(np.mean(out["gains"], axis=0), 3))
        for count, methods in out["summary"].items():
            for k, values in methods.items():
                print(count, k, {name:round(x, 4) for name, x in values["macro"].items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
