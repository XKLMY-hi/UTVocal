"""Train a masked-set correction on arpeggio-to-scale transfer. No codec or bank inputs."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from experiments import singer_data as ds, reference_cases as cases
from utvocal import singer_prior as sp
from utvocal.provenance import sha256


def objective(model, values, consistency):
    x, mask, vowel, midi, mode, fitted, truth = values
    out = fitted+model(x, mask, vowel, midi, mode)
    primary, secondary = out.chunk(2, 0)
    error = F.smooth_l1_loss(out, truth.repeat(2, 1), beta=.45)
    difference = F.smooth_l1_loss(primary, secondary, beta=.45)
    return error+consistency*difference, error, difference


def selection(summary):
    """Missing-vowel shape and resistance to source pitch on ordinary singing."""
    return summary["mae_db"]+.20*summary["source_sd_db"]


def train(train_set, valid_set, width, *, steps, batch, interval, seed, consistency,
          encoder="dense", stretch=0., center="pooled"):
    support, population = cases.means(train_set, center)
    train = cases.Design(train_set, support, population)
    valid = cases.Design(valid_set, support, population)
    gains = cases.fit_gains(train)
    sampler = cases.Sampler(train, gains, seed, stretch=stretch)
    torch.manual_seed(seed)
    model = sp.network(width, encoder)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.025)
    history, best = [], None
    start = time.perf_counter()
    for step in range(1, steps+1):
        optimizer.param_groups[0]["lr"] = .0015*min(1., step/80)*(.55+.45*math.cos(math.pi*step/steps))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, error, variation = objective(model, sampler.draw(batch), consistency)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        if step != steps and step % interval:
            continue
        summary = cases.evaluate(valid, gains, model)["4"]["macro"]["learned"]
        score = selection(summary)
        if best is None or score < best[0]:
            best = (score, step, deepcopy(model.state_dict()))
        history.append(dict(step=step, fit=float(error.detach()), variation=float(variation.detach()),
                            elapsed=time.perf_counter()-start, selection=score, **summary))
        print(step, round(score, 4), round(summary["mae_db"], 3), round(summary["source_sd_db"], 3), flush=True)
    model.load_state_dict(best[2])
    state = dict(format=sp.FORMAT, config=dict(width=width, encoder=encoder), network=best[2], step=best[1],
                 support=torch.from_numpy(support), population=torch.from_numpy(population),
                 gains=torch.from_numpy(gains))
    info = dict(parameters=sum(p.numel() for p in model.parameters()), step=best[1], history=history,
                gains=gains.tolist(), train_pairs=len(train.episodes), valid_pairs=len(valid.episodes))
    return state, info


def proof(path):
    return dict(development=sha256(path), training=sha256(Path(__file__)),
                data=sha256(Path(ds.__file__)), design=sha256(Path(cases.__file__)),
                model=sha256(Path(sp.__file__)))


def report(target, training, prior):
    design = cases.Design(target, prior.support, prior.population)
    common = dict(d=design, gains=prior.gains, model=prior.model, gallery=training)
    return dict(ordinary=cases.evaluate(**common, counts=(1, 2, 3, 4, 5)),
                extra=cases.evaluate(**common, counts=(4, 5), modes=(1, 2, 3, 4)))


def run(a):
    data = ds.read(a.data)
    if data["script"] != sha256(Path(ds.__file__)):
        raise ValueError("Rebuild the development panel with this reader")
    training = ds.aggregate(data, "train")
    validation = ds.aggregate(data, "valid")
    provenance = proof(a.data)
    if a.frozen:
        if not a.reserved:
            raise ValueError("Expected an independent reserved panel")
        path = a.frozen
        model, saved = sp.SingerPrior.load(path)
        if saved != provenance:
            raise ValueError("Training source or analysis code changed")
        heldout = ds.read(a.reserved)
        if (any(data[k] != heldout[k] for k in ("script", "manifest", "analysis", "version"))
                or {t["source"] for t in data["tracks"]} & {t["source"] for t in heldout["tracks"]}):
            raise ValueError("Incompatible test panel or shared recording")
        target = ds.aggregate(heldout, "test")
        results = dict(split="test", reserved=sha256(a.reserved))
        a.out.mkdir(parents=True)
    else:
        if a.reserved:
            raise ValueError("The test file is not a training input")
        a.out.mkdir(parents=True)
        settings = {k:getattr(a, k) for k in ("width", "steps", "interval", "batch", "seed", "consistency",
                                             "encoder", "stretch", "center")}
        state, info = train(training, validation, **settings)
        path = a.out/"singer.pt"
        with path.open("xb") as f:
            torch.save(dict(state, proof=provenance, training=settings), f)
        model, saved = sp.SingerPrior.load(path)
        if saved != provenance:
            raise ValueError("Inconsistent saved model")
        target = validation
        results = dict(split="valid", training=settings, **info)
    summary = report(target, training, model)
    if not a.frozen:
        replay = selection(summary["ordinary"]["4"]["macro"]["learned"])
        if abs(replay-min(x["selection"] for x in info["history"])) > 1.e-5:
            raise ValueError("Selected model did not replay validation")
    results.update(**summary, proof=provenance, credit=data["credit"], checkpoint=sha256(path),
                   torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads())
    with (a.out/"metrics.json").open("x", encoding="utf8") as stream:
        json.dump(results, stream, allow_nan=False, indent=2)
    for group in ("ordinary", "extra"):
        for name, row in summary[group]["4"]["macro"].items():
            print(group, name, *(round(row[k], 4) for k in ("mae_db", "source_sd_db", "vowel", "identity")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--reserved", type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--interval", type=int, default=100)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1939)
    parser.add_argument("--consistency", type=float, default=.25)
    parser.add_argument("--encoder", choices=("dense", "filter"), default="dense")
    parser.add_argument("--center", choices=cases.CENTERS, default="pooled")
    parser.add_argument("--stretch", type=float, default=0.)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if (args.out.exists() or min(args.threads, args.steps, args.interval, args.batch, args.width) < 1
            or args.seed < 0 or not 0. <= args.consistency <= 10. or not 0. <= args.stretch <= .6):
        parser.error("Use a new directory and finite training settings")
    torch.set_num_threads(args.threads)
    run(args)
