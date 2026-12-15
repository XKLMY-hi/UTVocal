"""Check a complete numeric report and optionally compare two runs case by case."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def index_cases(report):
    if report.get("window") != "note_start_v1":
        raise ValueError("Unknown or obsolete scoring window")
    p = report["protocol"]
    labels = {f"- {syllable}{suffix}" for suffix in p["layers_midi"]
              for syllable in p["vowels"] + p["consonant_vowels"]}
    expected = {(alias, shift, ratio) for alias in labels
                for shift in p["offsets_cents"] for ratio in p["length_ratios"]}
    sources = {s["alias"]: s for s in report["sources"]}
    if sources.keys() != labels or len(sources) != len(report["sources"]):
        raise ValueError("Unexpected, missing or duplicated source")
    index = {}
    for row in report["cases"]:
        key = row["alias"], row["cents"], row["ratio"]
        if key in index or key not in expected:
            raise ValueError(f"Duplicate or unknown case: {key}")
        count = round(sources[key[0]]["native"]*key[2])
        # Independent sample-count check for 50 ms windows, 10 ms step at 48 kHz.
        frames = 1 + (count-2400)//480
        if (row["length_error"] != 0 or count != row["samples"] or frames < 1 or frames != row["frames"]
                or not 0 <= row["within_50"] <= row["detected"] <= frames):
            raise ValueError(f"Invalid denominator or hit count: {key}")
        index[key] = row["within_50"]/frames
    if index.keys() != expected:
        raise ValueError("Incomplete case matrix")
    return index


def differences(deltas):
    return dict(cases=len(deltas), mean_pp=100*mean(deltas), median_pp=100*median(deltas),
                improved=sum(d > 0 for d in deltas), unchanged=sum(d == 0 for d in deltas),
                regressed=sum(d < 0 for d in deltas))


def compare(before, after):
    a, b = index_cases(before), index_cases(after)
    if a.keys() != b.keys() or before["sources"] != after["sources"]:
        raise ValueError("Source recordings, slicing or grid changed")
    if before["protocol"]["layers_midi"] != after["protocol"]["layers_midi"]:
        raise ValueError("Target pitches changed")
    if any(before[k] != after[k] for k in ("device", "numpy", "torch", "window")):
        raise ValueError("Evaluation environment changed")
    delta = {key: b[key]-value for key, value in a.items()}
    return dict(overall=differences(list(delta.values())),
                cells={f"{shift}:{ratio}": differences([v for k, v in delta.items()
                                                        if k[1:] == (shift, ratio)])
                       for shift in before["protocol"]["offsets_cents"]
                       for ratio in before["protocol"]["length_ratios"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", nargs="?", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf8"))
    if args.candidate is None:
        rows = index_cases(baseline)
        print(len(rows), "validated cases. Macro hit rate", mean(rows.values()))
    else:
        result = compare(baseline, json.loads(args.candidate.read_text(encoding="utf8")))
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
