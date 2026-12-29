"""Offline arithmetic checks for the published UTVocal TR-02 aggregates.

Uses Python 3.10+ and the standard library. Does not run a model.
"""
import json
import math
from pathlib import Path


def check(condition, context):
    if not condition:
        raise ValueError(context)


def verify_ranks(panel):
    n = panel["candidates"]
    check((n, panel["vowel_centers"], panel["duration_ms"]) == (12, 103, 80),
          "Unexpected test panel")
    expected = {"C1": (5, 90, 9), "A": (1, 83, 6), "B": (4, 87, 6), "C": (1, 78, 7)}
    check(set(expected) == set(panel["systems"]), "Unexpected systems")
    for tag, row in panel["systems"].items():
        hist = row["own_rank_histogram"]
        check(len(hist) == n and sum(hist) == n and
              all(type(v) is int and v >= 0 for v in hist), tag)
        # A target ranked k beats n-k other references in this panel.
        wins = sum((n - k) * count for k, count in enumerate(hist, start=1))
        rank = sum(k * count for k, count in enumerate(hist, start=1)) / n
        pairs = n * (n - 1)
        better = row["better_than_no_reference"]
        check((hist[0], wins, better) == expected[tag], tag)
        gap = row["no_reference_db"] - row["own_db"]
        check(math.isfinite(gap) and gap > 0, tag)
        print(f"{tag:>2}  top-1 {hist[0]}/{n}  mean rank {rank:.2f}  "
              f"pair wins {wins}/{pairs} ({wins / pairs:.1%})  "
              f"better than none {better}/{n}  mean gain {gap:.3f} dB")


def verify_acoustics(panel):
    rows = panel["measurements_db"]
    check(panel["works"] * 8 == panel["windows"] == 96, "Window count")
    check([r["condition"] for r in rows] ==
          ["baseline", "motion_5ms", "curve_20ms"], "Acoustic rows")
    for row in rows:
        def delta(key):
            item = row[key]
            return item["multiscale"] - item["self_attention"]

        frame, window = delta("frame"), delta("window")
        check(frame < 0 < window, row["condition"])
        count = row["window"]["multiscale_lower_works"]
        check(0 <= count <= panel["works"], row["condition"])
        print(f"{row['condition']:>12}  multiscale minus self-attention  "
              f"frame {frame:+.4f}  window {window:+.4f} dB")


def verify_decoders(panel):
    check((panel["singers"], panel["works"], panel["windows"]) == (1, 9, 127),
          "Decoder panel")
    rows = panel["measurements_db"]
    check(len(rows) == 6, "Decoder row count")
    for mode in ("measured", "predicted"):
        group = {r["decoder"]: r for r in rows if r["input"] == mode}
        check(set(group) == {"reference", "frequency", "hybrid"}, mode)
        for decoder in ("frequency", "hybrid"):
            ref, row = group["reference"], group[decoder]
            gap = row["harmonic_gap"] - ref["harmonic_gap"]
            stop = row["stop_energy"] - ref["stop_energy"]
            check(gap < 0 < stop, f"{mode} {decoder}")
            print(f"{mode:>9}  {decoder:>9} minus reference  "
                  f"harmonic gap {gap:+.4f}  stop energy {stop:+.4f} dB")


def main():
    data = json.loads(Path(__file__).with_name("TR-02.json").read_text(encoding="utf-8"))
    verify_ranks(data["singer_test"])
    verify_acoustics(data["acoustic_test"])
    verify_decoders(data["decoder_test"])
    print("TR-02 aggregate checks passed. No audio or model evaluated.")


if __name__ == "__main__":
    main()
