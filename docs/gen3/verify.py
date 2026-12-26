"""Check the published aggregates for UTVocal 3.0 TR-01.

Offline only. Python 3.10+ and NumPy. This does not load or run a model.
"""
import json
import math
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, tolerance=1e-5):
    require(math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0),
            f"{actual!r} != {expected!r}")


def paired(deltas):
    x = np.asarray(deltas, dtype=float)
    require(x.ndim == 1 and x.size and np.isfinite(x).all(), "invalid pairs")
    # Restart with the same order for each paired contrast.
    ids = np.random.default_rng(20261226).integers(0, x.size, size=(10000, x.size))
    ci = np.percentile(x[ids].mean(axis=1), (2.5, 97.5))
    return float(x.mean()), int((x < 0).sum()), ci


def check(report):
    score = report["score"]
    n = score["works"]
    require(n == 9 and score["conditions"] == ["M", "P", "A", "Z"], "wrong series")
    require(score["onset_windows"] + score["interior_windows"] == 57, "window count")
    require(sum(score["frames"].values()) == 57 * 140, "cropped frame count")
    metrics = score["macro_db"]
    for label, row in metrics.items():
        require(len(row) == 4 and all(math.isfinite(v) and v >= 0 for v in row), label)
    for j in range(4):
        parts = ("guide", "transcribed")
        weighted = sum(metrics[k][j] * score["song_counts"][k] for k in parts)
        close(weighted / n, metrics["all"][j], 2e-6)
    close(metrics["interior"][1], metrics["interior"][2])
    for idx, tag in enumerate(("P-M", "A-P", "Z-A")):
        rec = report["contrasts"][tag]
        delta = rec["anonymous_deltas_db"]
        require(len(delta) == n, "one difference per work")
        change, wins, bounds = paired(delta)
        close(change, rec["mean_db"])
        close(change, metrics["all"][idx + 1] - metrics["all"][idx], 2e-6)
        require(wins == rec["improved"], "wrong win count")
        require(len(rec["bootstrap_95_db"]) == 2, "two interval limits")
        for a, b in zip(bounds, rec["bootstrap_95_db"]):
            close(a, b)
        print(f"{tag}: {change:+.5f} dB   [{bounds[0]:+.5f}, {bounds[1]:+.5f}]   {wins}/{n}")
    tl = report["timeline"]
    for tag in ("P", "A"):
        t = tl[tag]
        require(t["onset_count"] == 36 and t["overlaps_breath"] <= t["marked_breath"], tag)
        close((t["ordinary"] - t["missed"]) / (t["ordinary"] + t["false"]), t["iou"])
    close(tl["P"]["onset_proposal_ms"], tl["A"]["onset_proposal_ms"])
    print("Missed / extra frames:", *(tl["A"][k] - tl["P"][k] for k in ("missed", "false")))
    swap = report["vowel_probe"]["replace"]
    for row in swap:
        require(0 <= row["both"] <= min(row["speaker"], row["requested"]) <=
                max(row["speaker"], row["requested"]) <= row["observations"], "joint count")
        require(0 <= row["original"] <= row["observations"] == 68, "reference count")
    print("At 0 semitones:", *(f"{swap[1][k] / 68:.1%}" for k in ("original", "requested", "both")))
    s = report["sustain"]
    require([m["corrections"] for m in s["periodic"]] == [0, 1, 2], "preview passes")
    require(all(m["frames"] == 11610 and m["probes"] == 45 and m["misses"] == 0
                for m in s["periodic"]), "probe counts")
    require(s["replay_peak_error"] == s["unrequested_breath_samples"] == 0, "replay")
    for system in ("GPU", "CPU"):
        items = [report["runtime"][system + k]["full_seconds"] for k in ("1", "2")]
        require(all(0 < t["p50"] <= t["p95"] for t in items), "latency quantiles")
        print(f"{system}: slower full-path warm P95 = {max(t['p95'] for t in items):.3f} s")
    print("OK: arithmetic and internal consistency only.")


if __name__ == "__main__":
    check(json.loads(Path(__file__).with_name("results.json").read_bytes()))
