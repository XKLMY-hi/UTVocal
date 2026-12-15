"""Cache versioned V2 acoustic controls alongside the processed PCM corpus."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utvocal.pretrain.features import build
from utvocal import analysis_v2 as ac


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--analysis", choices=ac.VERSIONS, default=ac.VERSION)
    args = parser.parse_args()
    build(args.data, args.out, args.workers, version=args.analysis)
