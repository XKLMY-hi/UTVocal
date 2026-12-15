"""Check a completed run directory and estimate remaining compute using measured timings."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from utvocal.pretrain.review import review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--audit",type=Path,help="Audit report for the same stores and crop length")
    parser.add_argument("--hourly",type=float,help="Optional compute charge per hour, in your chosen currency")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh review path")
    torch.set_num_threads(2)
    audit = json.loads(args.audit.read_text(encoding="utf8")) if args.audit else None
    result = review(args.run,audit=audit,price=args.hourly)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print("step",result["step"],"/",result["planned"],"best",result["best_step"],result["best_score"])
    print(result["projection"])
    for warning in result["warnings"]:
        print("Check",warning)
    if not result["local_code_matches"]:
        print("Local training code differs from this run. Use the original version for resume.")
