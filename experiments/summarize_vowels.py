"""Aggregate paired cases, checking the real probe against the frozen benchmark."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median


def summarize(report, baseline):
    groups = report["groups"]
    rows = report["records"]
    if not groups or report["profile"] != baseline["protocol"] or groups.keys() != report["profile"]["layers_midi"].keys():
        raise ValueError("Wrong protocol or layers")
    contexts = "thr" if "t" in groups[next(iter(groups))]["raw"] else "ksnm"
    expected = {(layer, ctx, label) for layer in groups for ctx in "V"+contexts for label in range(5)}
    if len(rows) != len(expected) or {(r["layer"], r["ctx"], r["label"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicated source matrix")
    if len({r["source"]["file_sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated recording")
    # Require exact k-row reproduction before interpreting the expanded set.
    if "k" in contexts:
        refs = {(r["layer"], r["condition"]): r["predictions"] for r in baseline["retrieval"]}
        for layer, group in groups.items():
            for condition in ("input", "-1200", "-400", "0", "400", "1200"):
                key = "raw" if condition == "input" else "v1:"+condition
                if group[key]["k"]["pred"] != refs.get((layer, condition)):
                    raise ValueError(f"Baseline mismatch: {layer} {key}")

    out = {}
    for key in next(iter(groups.values())):
        for group in groups.values():
            if set(group[key]) != set(contexts) or any(len(v["margin"]) != 5 for v in group[key].values()):
                raise ValueError("Incomplete query matrix")
        result = {}
        for ctx in contexts:
            result[ctx] = sum(sum(m > 0 for m in group[key][ctx]["margin"])
                              for group in groups.values())
        result["total"] = sum(result.values())
        margins = [m for group in groups.values() for ctx in contexts for m in group[key][ctx]["margin"]]
        result["median_margin"] = median(margins)
        if ":" in key:
            arm, shift = key.split(":")
            ref = "v1:"+shift
            transitions = [(a>0, b>0) for group in groups.values() for ctx in contexts
                           for a,b in zip(group[ref][ctx]["margin"], group[key][ctx]["margin"], strict=True)]
            result["recovered"] = transitions.count((False, True))
            result["lost"] = transitions.count((True, False))
            result["macro_f0"] = mean(r["controls"][key][0]/r["controls"][key][1] for r in rows)
            result["query_f0"] = mean(r["controls"][key][0]/r["controls"][key][1]
                                      for r in rows if r["ctx"] != "V")
            if abs(int(shift)) == 1200:
                result["shared_hz_mae_db"] = median(r["shared_hz_mae_db"][arm][shift] for r in rows)
        out[key] = result
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/numeric/v1/report.json"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf8"))
    baseline = args.baseline.read_bytes()
    if sha256(baseline).hexdigest() != report["baseline"]:
        parser.error("Expected the baseline used to generate this report")
    data = summarize(report, json.loads(baseline))
    print(json.dumps(data, allow_nan=False, indent=2))
