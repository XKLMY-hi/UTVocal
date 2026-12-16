"""Freeze, reload and compare aligned acoustic models and matched bank swaps."""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from experiments import joint_examples as ex, joint_panel as panel, train_joint as trainer
from utvocal.joint import acoustics as ja
from utvocal.provenance import sha256


def verified(path, root, field, device):
    proof = trainer.signature(root, field)
    report = json.loads((path/"report.json").read_text(encoding="utf8"))
    model, info = ja.Prior.load(path/"best.pt", field, device)
    if (info != proof or report["proof"] != proof or report["history"][-1]["step"] != report["settings"]["steps"]
            or report["sha256"] != sha256(path/"best.pt")
            or min(report["history"], key=lambda r:r["score"])["step"] != report["best_step"]):
        raise ValueError("Incomplete experiment or changed best model, recipe, data or code")
    return model, report


def run(args):
    projection, _ = ex.field_from(args.field, args.data)
    cohorts = ex.TRAIN+ex.EVALUATION if args.external else ex.TRAIN
    if len({p.name for p in args.runs}) != len(args.runs):
        raise ValueError("Use distinct run names")
    if args.split == "test" and not args.valid:
        raise ValueError("Provide the recorded validation decision before evaluating test rows")
    if args.valid:
        earlier = json.loads(args.valid.read_text(encoding="utf8"))
        if (earlier["split"] != "valid" or earlier["study"] != sha256(Path(__file__))
                or earlier["panel"] != sha256(Path(panel.__file__))):
            raise ValueError("Use the matching evaluation protocol")
        for path in args.runs:
            if earlier["runs"][path.name]["checkpoint"] != sha256(path/"best.pt"):
                raise ValueError("No matching validation result")
    data, layers, references = {}, {}, {}
    for singer in cohorts:
        group, support, hidden, banks = panel.load(args.data, singer, projection, args.split)
        data[singer] = group, support, hidden
        layers[singer] = banks
        references[singer] = dict(songs=sorted(support.songs), registers=support.counts,
                                  index=sha256(args.data/singer/"index.json"),
                                  query_songs=sorted({r.song for r in group.rows}), windows=len(group.labels))
    results = dict(split=args.split, field=sha256(args.field), external=args.external,
                   study=sha256(Path(__file__)), panel=sha256(Path(panel.__file__)), references=references,
                   valid=sha256(args.valid) if args.valid else None, runs={})
    for path in args.runs:
        start = time.perf_counter()
        model, log = verified(path, args.data, args.field, args.device)
        item = results["runs"][path.name] = dict(checkpoint=log["sha256"], step=log["best_step"],
                                                config=log["architecture"], singers={})
        for singer in cohorts:
            group, support, hidden = data[singer]
            scores = panel.ablations(group, model, support, hidden, {k:layers[k] for k in (*ex.TRAIN, singer)})
            item["singers"][singer] = scores
            primary = scores["full"]
            if args.split == "valid" and singer in ex.TRAIN:
                record = next(r for r in log["history"] if r["step"] == log["best_step"])
                if abs(record["by_singer"][singer]["score"]-primary["metrics"]["score"]) > 1.e-5:
                    raise ValueError("Reloaded validation does not match the recorded score")
            print(path.name, singer, "score", round(primary["metrics"]["score"], 4),
                  "mae", round(primary["window_db"], 3), "classification", primary["all"]["correct"],
                  "/", primary["all"]["total"], "seconds", round(time.perf_counter()-start, 1), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "field", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True, nargs="+")
    p.add_argument("--split", required=True, choices=("valid", "test"))
    p.add_argument("--external", action="store_true")
    p.add_argument("--valid", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        p.error("Keep reports outside the cache with unique names")
    torch.set_num_threads(1)
    out = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(out, f, allow_nan=False, ensure_ascii=False, indent=2)
