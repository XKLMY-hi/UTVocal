"""Create the local pretraining corpus. Use --synthetic-only for a smoke test."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utvocal.pretrain.corpus import prepare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", required=True, type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--synthetic-only", action="store_true")
    sources.add_argument("--with-nitech", action="store_true", help="Include the original Japanese 48 kHz songs")
    parser.add_argument("--takes", type=int, default=64)
    args = parser.parse_args()
    prepare(args.raw, args.out, synthetic_only=args.synthetic_only, takes=args.takes, with_nitech=args.with_nitech)
