"""Paired measurement across disjoint CV rows using frozen original and host reports."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import original_reference, worldline_reference
from experiments.compare_vowels_v2 import GROUPS, SHIFTS, summarize
from utvocal.provenance import sha256


SYSTEMS = ("original", "worldline", "v1", "v2")
VOWELS = "aiueo"


def load(paths):
    panel = {}
    for path in paths:
        document = json.loads(path.read_text(encoding="utf8"))
        key = document["panel"]
        if key not in GROUPS or key in panel:
            raise ValueError("Expected distinct known panels")
        panel[key] = document
        if document["summary"] != summarize(document["cases"]):
            raise ValueError("Report summary does not match individual cases")
    return panel


def join(candidate, original, worldline):
    if not candidate or candidate.keys() != original.keys() or candidate.keys() != worldline.keys():
        raise ValueError("Need matching panels for every system")
    sources, rows = set(), []
    first = next(iter(candidate))
    anchor, host = candidate[first], worldline[first]
    templates = {r["sha256"] for r in anchor["templates"]}
    if len(templates) != len(anchor["templates"]):
        raise ValueError("Repeated template recording")
    for key in candidate:
        item = candidate[key]
        list(worldline_reference.verify_panel(item))
        if any(item[field] != anchor[field] for field in ("v1", "v2", "step", "device", "templates")):
            raise ValueError("Inconsistent weights, renderer or gallery")
        if any(worldline[key][k] != host[k] for k in ("core", "native", "probe")):
            raise ValueError("UTvTU host changed across panels")
        original_reference.compare(original[key], item)
        worldline_reference.pair(worldline[key], item)
        for new, old, baseline in zip(item["cases"], original[key]["cases"], worldline[key]["cases"], strict=True):
            if new["sha256"] in sources | templates:
                raise ValueError("A waveform was reused as another case or template")
            sources.add(new["sha256"])
            if any(row["prediction"]["raw"]["pred"] != new["prediction"]["raw"]["pred"]
                   for row in (old, baseline)):
                raise ValueError("Different raw reference")
            data = dict(panel=key, layer=new["layer"], vowel=VOWELS[new["label"]], raw=new["prediction"]["raw"]["hit"])
            for name, source in zip(SYSTEMS, (old, baseline, new, new), strict=True):
                controls = {}
                for shift in SHIFTS:
                    label = f"{name}/{shift}"
                    p = source["pitch"][label]
                    if p["frames"] < 1 or p["frames"] != new["pitch"][f"v2/{shift}"]["frames"]:
                        raise ValueError("Pitch counts differ")
                    if not (0 <= p["within_50"] <= p["detected"] <= p["frames"]
                            and 0 <= p["octave_errors"] <= p["detected"]-p["within_50"]):
                        raise ValueError("Invalid audio pitch counts")
                    replies = {g:source["prediction"][label+"/"+g] for g in ("own", "raw")}
                    if any(r["hit"] != (r["pred"] == new["label"]) for r in replies.values()):
                        raise ValueError("Invalid retrieval result")
                    controls[shift] = dict(pitch=p, **replies)
                data[name] = controls
            rows.append(data)
    return rows


def movement(trials, field):
    hits = np.array([[r[q][field]["hit"] for q in SHIFTS] for r in trials], dtype=bool)
    pred = np.array([[r[q][field]["pred"] for q in SHIFTS] for r in trials])
    return dict(all_correct=int(hits.all(1).sum()), stable_response=int(((pred == pred[:, 1:2]) & (pred >= 0)).all(1).sum()),
                down_lost=int((hits[:, 1] & ~hits[:, 0]).sum()), up_lost=int((hits[:, 1] & ~hits[:, 2]).sum()))


def transition(a, b):
    return dict(improved=sum(not x and y for x, y in zip(a, b, strict=True)),
                regressed=sum(x and not y for x, y in zip(a, b, strict=True)))


def aggregate(rows):
    if not rows:
        raise ValueError("No CV probes")
    results = {}
    for name in SYSTEMS:
        trials = [r[name] for r in rows]
        systems = {}
        for shift in SHIFTS:
            group = [r[shift] for r in trials]
            frames = {k:sum(r["pitch"][k] for r in group) for k in
                      ("frames", "detected", "within_50", "octave_errors")}
            reply = {}
            for g in ("own", "raw"):
                before = [r[g]["hit"] for r in group]
                after = [r["v2"][shift][g]["hit"] for r in rows]
                reply[g] = dict(correct=sum(before), paired_to_v2=transition(before, after),
                                errors=Counter(r["vowel"] for r, ok in zip(rows, before, strict=True) if not ok),
                                median_db=float(np.median([r[g]["own_db"] for r in group])),
                                median_margin=float(np.median([r[g]["margin_db"] for r in group])))
            systems[str(shift)] = dict(pitch=frames, **reply)
        results[name] = dict(shifts=systems, across={g:movement(trials, g) for g in ("own", "raw")})
    return dict(n=len(rows), raw_correct=sum(r["raw"] for r in rows), systems=results)


def run(a):
    candidate, baseline, world = map(load, (a.candidate, a.original, a.worldline))
    rows = join(candidate, baseline, world)
    first = next(iter(candidate))
    groups = dict(all=aggregate(rows))
    for field in ("panel", "layer"):
        for key in sorted({r[field] for r in rows}):
            groups[field+"/"+key] = aggregate([r for r in rows if r[field] == key])
    if set(candidate) == set(GROUPS):
        groups["reserved_rows"] = aggregate([r for r in rows if r["panel"] != "ksnm"])
    return dict(step=candidate[first]["step"], voice=candidate[first]["v2"], original=original_reference.ORIGINAL,
                worldline=world[first]["native"], script=sha256(Path(__file__)), groups=groups,
                inputs={key:[sha256(path) for path in getattr(a, key)] for key in ("candidate", "original", "worldline")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "original", "worldline"):
        p.add_argument("--"+name, nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json":
        p.error("Use a new JSON report")
    result = run(a)
    data = json.dumps(result, allow_nan=False, indent=2)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", encoding="utf8") as f:
        f.write(data)
    print(result["step"], result["groups"]["all"]["n"])
