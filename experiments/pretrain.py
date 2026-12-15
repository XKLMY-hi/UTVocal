"""Start or resume V2 codec training with a pinned JSON recipe."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from utvocal.pretrain.runner import Recipe, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int, help="Absolute step cap, does not change LR schedule")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("Expected a positive thread count")
    torch.set_num_threads(args.threads)
    cfg = Recipe.parse(json.loads(args.recipe.read_text(encoding="utf8")))
    run(args.data, args.features, cfg, args.out, args.device, resume=args.resume,
        stop_after=args.stop_after, log_every=args.log_every)
