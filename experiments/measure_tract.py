"""Paired, cross-recording pitch transfer for held singers and missing vowels.

At query time the only pitch supplied is a nominal group center, identical
for all five vowels. Never supply a query recording's measured deviation.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import fit_tract as fit, frequency_data as fd, singer_data as ds
from utvocal import analysis_v2 as ac
from utvocal.joint import tract as tr
from utvocal.joint.tract import VOWELS, N, K, DB
from utvocal.provenance import sha256


INDICES = np.arange(K)
NOTES = np.asarray(ds.ANCHORS)
METHODS = ("population", "copy", "shift4", "shift5", "field4", "field5")


def bound(x):
    return tr.zero_gain(np.maximum(x-x.max(-1, keepdims=True), -ac.LOG_SPAN/5))


def sources(field, pitch, measured):
    values = tr.zero_gain(measured)
    deviation = values-field.predict(pitch, INDICES)
    other = (deviation.sum(0)-deviation)/(K-1)
    data = field.collect(pitch, INDICES, values)
    full, missing = field.all_masks(data)
    return dict(copy=values, shift4=.6*other, shift5=.8*deviation+.2*.6*other, field4=missing, field5=full)


def predict(field, references, note):
    base = field.predict(note, INDICES)
    result = dict(population=base, copy=references["copy"])
    for name in ("shift4", "shift5"):
        result[name] = base+references[name]
    for name in ("field4", "field5"):
        result[name] = field.predict(note, INDICES, references[name])
    return {k:bound(v) for k, v in result.items()}


def trials(field, pair):
    source, query = pair
    if source.name != query.name:
        raise ValueError("Unpaired singer")
    keys, expected, predictions = [], [], defaultdict(list)
    for a in source.complete:
        refs = sources(field, source.pitch[a], source.env[a])
        for b in query.complete:
            if a == b:
                continue
            keys.append((NOTES[a], NOTES[b]))
            expected.append(query.env[b])
            for name, pred in predict(field, refs, NOTES[b]).items():
                predictions[name].append(pred)
    if not keys:
        raise ValueError("No cross-register pairs")
    return np.asarray(keys), np.stack(expected), {k:np.stack(v) for k, v in predictions.items()}


def score(keys, actual, prediction):
    diff = abs(prediction[:, :, None]-actual[:, None, :]).mean(-1)*DB
    matched = diff[:, INDICES, INDICES]
    distractors = np.where(np.eye(K)[None] > 0, np.inf, diff)
    hit = matched < distractors.min(-1)
    found = np.argmin(diff, axis=-1)
    distances = abs(keys[:, 1]-keys[:, 0])
    high = keys[:, 1] >= 69
    far = distances >= 12
    subset = {}
    for label, ids in (("all", np.ones(len(keys), bool)), ("far", far), ("high", high),
                       ("up", keys[:, 1]-keys[:, 0] >= 12), ("down", keys[:, 0]-keys[:, 1] >= 12)):
        if not ids.any():
            continue
        conf = np.eye(K, dtype=int)[found[ids]].sum(0)
        subset[label] = dict(total=int(ids.sum()*K), correct=int(hit[ids].sum()),
                             accuracy=float(hit[ids].mean()), mae_db=float(matched[ids].mean()),
                             vowel_mae_db=matched[ids].mean(0).tolist(), confusion=conf.tolist())
    sd = [prediction[keys[:, 1] == target].std(0).mean()*DB for target in np.unique(keys[:, 1])
          if (keys[:, 1] == target).sum() >= 2]
    if sd:
        subset["all"]["source_sd_db"] = float(np.mean(sd))
    return subset


def evaluate(groups, models):
    results = {}
    for name, pair in groups.items():
        keys, actual, predicts = trials(models[name], pair)
        results[name] = {k:score(keys, actual, v) for k, v in predicts.items()}
    return results


def summarize(results):
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for label in ("all", "far", "high", "up", "down"):
            values = [r[method][label] for r in results.values() if label in r[method]]
            if not values:
                continue
            avg = {k:float(np.mean([v[k] for v in values]))
                   for k in ("mae_db", "accuracy", "source_sd_db") if all(k in v for v in values)}
            total = sum(v["total"] for v in values)
            correct = sum(v["correct"] for v in values)
            confusion = np.sum([v["confusion"] for v in values], axis=0)
            summary[method][label] = dict(voices=len(values), total=total, correct=correct,
                                          confusion=confusion.tolist(), **avg)
    return summary


def print_metrics(label, summary):
    print(label, "MAE, hit, source SD, octave MAE/hit")
    for name, results in summary.items():
        r = results["all"]
        q = results.get("far", {})
        metrics = [r["mae_db"], r["accuracy"], r.get("source_sd_db"), q.get("mae_db"), q.get("accuracy")]
        print(f"{name:12s}", " ".join("-" if x is None else f"{x:.4f}" for x in metrics))


def crossfit(training, harmonic, prior):
    blocks = fit.contributions(training, harmonic=harmonic)
    return {s:tr.Field(fit.estimate(blocks, leave=s), prior, harmonic=harmonic) for s in training}


def run(data, root, model_dir, split, reserved=None):
    proof = fit.proof(data)
    panel = {}
    if split == "dev":
        panel["crossfit"] = fd.read_vocal(data, "train")
        panel["valid"] = fd.read_vocal(data, "valid")
        panel["japanese"] = {s:fd.halves(root, s) for s in ("nit", "pjs")}
    elif split == "reserved" and reserved:
        heldout, development = ds.read(reserved), ds.read(data)
        if (any(heldout[k] != development[k] for k in ("script", "manifest", "analysis", "version"))
                or {t["source"] for t in development["tracks"]} & {t["source"] for t in heldout["tracks"]}):
            raise ValueError("Incompatible panels or duplicated recordings")
        panel["test"] = fd.read_vocal(reserved, "test")
        panel["external"] = {"acv001":fd.halves(root, "acv001")}
    else:
        raise ValueError("Expected development or reserved targets")
    report = dict(split=split, proof=proof, study=sha256(Path(__file__)), models={})
    for label in ("plain", "harmonic"):
        file = model_dir/(label+".json")
        field, saved = tr.Field.load(file)
        if saved != proof or field.harmonic != (label == "harmonic"):
            raise ValueError("Use frozen matching parameters")
        rows = report["models"][label] = dict(sha256=sha256(file))
        for group, pairs in panel.items():
            models = (crossfit(pairs, field.harmonic, field.prior) if group == "crossfit"
                      else dict.fromkeys(pairs, field))
            detail = evaluate(pairs, models)
            rows[group] = dict(detail=detail, macro=summarize(detail))
            print_metrics(label+"/"+group, rows[group]["macro"])
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--joint", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--split", choices=("dev", "reserved"), required=True)
    ap.add_argument("--reserved", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or (args.split == "reserved") != bool(args.reserved):
        ap.error("Use a new report, provide held singers only for reserved evaluation")
    out = run(args.data, args.joint, args.models, args.split, args.reserved)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False, ensure_ascii=False)
