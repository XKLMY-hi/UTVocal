"""Verify PCM, partitioning, native band energy, and waveform-to-control alignment."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utvocal.pretrain.audit import check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="Also allow generated fixtures")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(path.resolve()) for path in
                                (args.data, args.features)):
        parser.error("Use a new report outside the data directories")
    report = check(args.data, args.features, blocks=args.blocks, full=not args.smoke)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("Verified", report["n"], "takes,", report["active_half_seconds"], "active half-second windows")
    for source, values in report["groups"].items():
        print(source, values["eligible"], "takes,", round(values["eligible_seconds"]/3600, 4), "hours")
