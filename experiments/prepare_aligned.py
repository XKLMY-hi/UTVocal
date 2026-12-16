"""Read one fixed public release and build a private, separately versioned acoustic cache."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from experiments import aligned_cache
from utvocal.pretrain import nitech


def sources(args):
    adapter = aligned_cache.module(args.singer)
    if args.singer == "acv001":
        return adapter.raw_archive(args.raw/"acv001"/adapter.ARCHIVE, args.unrar)
    if args.singer == "nit":
        return adapter.load(args.raw/nitech.ARCHIVE)
    if args.singer == "pjs":
        return adapter.load(args.raw/"pjs")
    raise ValueError("Unknown dataset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--singer", choices=tuple(aligned_cache.SIZE), required=True)
    parser.add_argument("--unrar", type=Path, help="Absolute path of UnRAR on this host, ACV only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    if (args.out.exists() or args.out.resolve().is_relative_to(args.raw.resolve())
            or bool(args.unrar) != (args.singer == "acv001")):
        parser.error("Use a fresh location outside the sources, providing --unrar only for ACV")
    torch.set_num_threads(1)
    print(aligned_cache.build(args.singer, sources(args), args.out, workers=args.workers))
