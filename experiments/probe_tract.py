"""Estimate recovery of reference pitch and transfer of identity, independently.

Keep the old five-register singer probe and its permutations, but work on
the new continuous-pitch population correction and stored vowel vectors.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import fit_tract as fit, frequency_data as fd, measure_tract as ev
from experiments import singer_data as ds, singer_probe as probe
from utvocal.joint import tract as tr
from utvocal.provenance import sha256


def layers(field, panel):
    groups = defaultdict(list)
    registers = {}
    for name, (source, _) in sorted(panel.items()):
        for center in (54, 66):
            anchors = [ds.ANCHORS.index(int(x)) for x in center+probe.LABELS]
            if not all(a in source.complete for a in anchors):
                continue
            registers[name] = center
            for a in anchors:
                refs = ev.sources(field, source.pitch[a], source.env[a])
                pred = ev.predict(field, refs, 60.)
                baseline = field.predict(source.pitch[a], ev.INDICES)
                for k, x in dict(raw=refs["copy"], residual=refs["copy"]-baseline,
                                 code=refs["field5"], average_code=refs["field5"].mean(0),
                                 hidden_code=refs["field4"], render4=pred["field4"],
                                 render5=pred["field5"]).items():
                    groups[k].append(x.ravel())
            break
    if not registers:
        raise ValueError("No complete reference octave")
    return {k:np.stack(v) for k, v in groups.items()}, registers


def recovery(field, training, held):
    if set(training) & set(held) or not set(training) <= ds.allowed("train"):
        raise ValueError("Use disjoint test performers")
    x, a = layers(field, training)
    y, b = layers(field, held)
    probes = {kind:{k:probe.readout(v, y[k], kind) for k, v in x.items()} for kind in ("linear", "rbf")}
    return dict(fit=a, evaluation=b, scores=probes, permutations=probe.PERMUTATIONS)


def gallery(field, training, held):
    """Compare with every same-group training singer present at target pitch and vowel."""
    results = {}
    for singer, pair in held.items():
        if singer in training:
            raise ValueError("An evaluation singer occurs in the training gallery")
        keys, true, estimates = ev.trials(field, pair)
        t = np.asarray([ds.ANCHORS.index(int(note)) for note in keys[:, 1]])
        others = [q for k, (_, q) in training.items() if singer.startswith("female") == k.startswith("female")]
        observed = np.stack([g.env[t] for g in others])
        live = np.stack([g.count[t].min(-1) > 0 for g in others])
        eligible = live.sum(0) > 0
        count = live[:, eligible].sum(0)[:, None]
        if not eligible.any():
            raise ValueError("No comparable gallery entries")
        rows = {}
        for method, y in estimates.items():
            own = abs(y-true).mean(-1)
            cost = abs(y[None]-observed).mean(-1)
            wins = ((cost > own[None]) & live[..., None]).sum(0)[eligible]
            rows[method] = dict(pairwise=float((wins/count).mean()), top1=float((wins == count).mean()),
                                chance=float(np.mean(1./(count+1))), compared=int(wins.size))
        results[singer] = rows
    return results


def run(data, models, reserved):
    path, split = (reserved, "test") if reserved else (data, "valid")
    if reserved:
        held, dev = ds.read(reserved), ds.read(data)
        if (any(held[k] != dev[k] for k in ("script", "manifest", "analysis", "version"))
                or {t["source"] for t in dev["tracks"]} & {t["source"] for t in held["tracks"]}):
            raise ValueError("Incompatible singer studies")
    train = fd.read_vocal(data, "train")
    test = fd.read_vocal(path, split)
    proof = fit.proof(data)
    out = dict(split=split, inputs=proof, target=sha256(path), probe=sha256(Path(__file__)),
               measure=sha256(Path(ev.__file__)), readout=sha256(Path(probe.__file__)), models={})
    for name in ("plain", "harmonic"):
        file = models/(name+".json")
        field, proof0 = tr.Field.load(file)
        if proof0 != proof:
            raise ValueError("Unexpected training sources")
        rows = gallery(field, train, test)
        means = {method:{k:float(np.mean([r[method][k] for r in rows.values()]))
                         for k in ("pairwise", "top1", "chance")} for method in ev.METHODS}
        pitch = recovery(field, train, test)
        out["models"][name] = dict(sha256=sha256(file), pitch=pitch, gallery=rows, macro=means)
        print(name, "RBF R²", {k:round(q["r2"], 3) for k, q in pitch["scores"]["rbf"].items()})
        print(name, "gallery", {k:round(q["pairwise"], 3) for k, q in means.items()})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "models", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--reserved", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    result = run(args.data, args.models, args.reserved)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
