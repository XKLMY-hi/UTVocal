"""Fixed-duration three-fold development comparison inside the 13 training performers."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import reference_cases as cases, train_singer, singer_data as ds
from utvocal import singer_prior as sp
from utvocal.provenance import sha256


def subset(panel, labels):
    keep = [panel.names.index(k) for k in labels]
    return ds.Panel(tuple(labels), panel.values[keep], panel.count[keep], panel.pitch[keep])


def fold_sets(panel):
    if set(panel.names) != ds.allowed("train"):
        raise ValueError("Select folds from the thirteen development singers only")
    female = [s for s in panel.names if s.startswith("female")]
    male = [s for s in panel.names if s.startswith("male")]
    for j in range(3):
        target = female[j::3]+male[j::3]
        yield subset(panel, [s for s in panel.names if s not in target]), subset(panel, target)


def summarize(results):
    output = {}
    for count in ("1", "4", "5"):
        all_rows = {singer:row for item in results for singer, row in item["values"][count]["singers"].items()}
        if set(all_rows) != ds.allowed("train"):
            raise ValueError("Incomplete cross-validation")
        panel = {}
        for method in ("population", "scalar", "learned"):
            summary = {k:float(np.mean([x[method][k] for x in all_rows.values()]))
                       for k in ("mae_db", "source_sd_db", "vowel", "identity", "top1", "chance")}
            for name in ("mae_db", "source_sd_db"):
                summary[name+"_better"] = sum(x[method][name] < x["scalar"][name] for x in all_rows.values())
            panel[method] = summary
        output[count] = panel
    return output


def run(a):
    info = ds.read(a.data)
    full = ds.aggregate(info, "train")
    report = {}
    for amount in a.consistency:
        folds = []
        for train, heldout in fold_sets(full):
            if set(train.names).intersection(heldout.names):
                raise ValueError("Singer leakage")
            # Exactly one evaluation at the preselected step. Never select a
            # duration or a checkpoint using the internal holdout scores.
            state, meta = train_singer.train(train, heldout, a.width, steps=a.steps, interval=a.steps,
                                             batch=64, seed=a.seed, consistency=amount,
                                             encoder=a.encoder, stretch=a.stretch, center=a.center)
            model = sp.network(**state["config"])
            model.load_state_dict(state["network"])
            design = cases.Design(heldout, state["support"].numpy(), state["population"].numpy())
            report_fold = cases.evaluate(design, state["gains"].numpy(), model, gallery=train, counts=(1, 4, 5))
            folds.append(dict(training=train.names, held=heldout.names, values=report_fold,
                              pairs=meta["train_pairs"]))
        summary = summarize(folds)
        report[str(amount)] = dict(summary=summary, folds=folds)
        print("consistency", amount, summary["4"]["learned"], flush=True)
    return dict(proof=train_singer.proof(a.data), credit=info["credit"], script=sha256(Path(__file__)),
                steps=a.steps, width=a.width, seed=a.seed, encoder=a.encoder, stretch=a.stretch, center=a.center,
                results=report, torch=str(torch.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1939)
    parser.add_argument("--consistency", nargs="+", type=float, default=[0., .25, .75])
    parser.add_argument("--encoder", choices=("dense", "filter"), default="dense")
    parser.add_argument("--center", choices=cases.CENTERS, default="pooled")
    parser.add_argument("--stretch", type=float, default=0.)
    args = parser.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json" or min(args.steps, args.width) < 1
            or len(set(args.consistency)) != len(args.consistency)
            or args.seed < 0 or not 0. <= args.stretch <= .6
            or not all(0. <= x <= 10. for x in args.consistency)):
        parser.error("Expected a fresh report and distinct valid weights")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
