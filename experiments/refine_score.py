"""Refine a joint model with predicted score timing plus disjoint-singer vowel episodes.

NIT/PJS training songs provide timing and acoustic labels. A separate
VocalSet task supervises stationary spectral shapes, never speech timing,
performance F0 or loudness. No ACV, private or external evaluation audio.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import evaluate_joint, joint_auxiliary as aux, joint_examples as ex
from experiments import joint_objective as jo, refine_data as data, train_joint as jt
from utvocal.joint import acoustics as ja
from utvocal.provenance import sha256


def proof(args):
    return dict(field=sha256(args.field), inputs=jt.signature(args.data, args.field),
                training=sha256(Path(__file__)), parent=sha256(args.parent/"best.pt"),
                vocalset=sha256(args.vowels), timing=sha256(args.timing), tuner=sha256(args.tuner),
                nit=sha256(args.nit/"index.json"), pjs=data.sc.pjs.SHA,
                code={m.__name__:sha256(Path(m.__file__)) for m in (data, data.voice, data.sc, aux, aux.ev, aux.ds)})


def selection(typical, extra):
    # Keep cross-song acoustic errors primary. Validation performers have
    # no training utterances, even in the auxiliary data.
    score = .5*(typical["single"]["mean"]+typical["full"]["mean"])
    held = np.mean([extra[tag]["model"]["summary"]["mae_db"] for tag in ("full", "hidden")])
    return float(.7*score+.3*held/6.)


def fit(args):
    started = time.perf_counter()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model, parent = evaluate_joint.verified(args.parent, args.data, args.field, device)
    if model.model.mode != "guided":
        raise ValueError("Expected an initially reference-conditioned model")
    provenance = proof(args)
    if provenance["vocalset"] != parent["field"]["vocalset"]["panel"]:
        raise ValueError("Use the same training / validation speaker grouping as the vowel field")
    train = [r for s in ex.TRAIN for r in ex.cache.read(args.data/s, s, "train")]
    support, observations = ex.crossfit(model.projection, train)
    score_train, coverage = data.scores(args, "train")
    score_valid, valid_info = data.scores(args, "valid")
    aligned = jo.Batches([ex.example(r) for r in train], support, model.table, args.length, args.seed)
    notation = jo.Batches([s.proposed() for s in score_train], support, model.table, args.length, args.seed)
    if len(notation.targets) >= len(aligned.targets) or len(score_train) != 87 or len(score_valid) != 19:
        raise ValueError("Unexpected score coverage")
    profiles = dict(single={s:ex.profile(model.projection, ex.single_layer(obs, 63), name="single-63")
                            for s, obs in observations.items()},
                    full={s:ex.profile(model.projection, obs) for s, obs in observations.items()})
    extra = aux.make(args.vowels, model.projection, model.table, "train", seed=args.seed)
    held = aux.make(args.vowels, model.projection, model.table, "valid")
    del train, score_train
    network = model.model
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=.015)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    settings = {k:getattr(args, k) for k in ("device", "seed", "steps", "interval", "aux", "aux_count",
                                            "batch", "length", "lr", "predicted")}
    history, best = [], float("inf")
    report = dict(format=ja.FORMAT, settings=settings, architecture=parent["architecture"], proof=provenance,
                  train_frames=len(notation.targets), aligned_frames=len(aligned.targets),
                  train_coverage=coverage, validation_coverage=valid_info,
                  auxiliary_training=len(extra.tasks.note), auxiliary_validation=len(held.tasks.note),
                  auxiliary_singers=extra.names, validation_singers=held.names, history=history,
                  preparation_s=time.perf_counter()-started)
    print("prepared", report["train_frames"], "frames", report["auxiliary_training"], "vowel trials",
          round(report["preparation_s"], 1), "s", flush=True)
    costs, seconds = [], []
    for i in range(args.steps+1):
        if i:
            if i == 1 or (i-1)%args.interval == 0:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
            jt.sync(device)
            start = time.perf_counter()
            network.train()
            optimizer.param_groups[0]["lr"] = jt.schedule(i, args.steps, args.lr)
            optimizer.zero_grad(set_to_none=True)
            # Both variants see the same song crops and support choices. Keep
            # model dropout on those crops independent of auxiliary dropout.
            torch.manual_seed(args.seed+i)
            source = notation if ((i-1)%4) < args.predicted else aligned
            x = source.take(i, args.batch, network.mode, device)
            regular = jo.objective(network(*x[:4]), *x[4:])
            auxiliary = extra.loss(network, i, args.aux_count, device) if args.aux else regular.detach()*0.
            total = regular+args.aux*auxiliary
            total.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            costs.append([float(regular.detach()), float(auxiliary.detach())])
            jt.sync(device)
            seconds.append(time.perf_counter()-start)
        if i%args.interval and i != args.steps:
            continue
        speed = jt.performance(device, seconds, args.batch, args.length) if seconds else None
        network.eval()
        typical = {k:data.evaluate(model, score_valid, v) for k, v in profiles.items()}
        independent = held.evaluate(network, device)
        risk = selection(typical, independent)
        record = dict(step=i, elapsed_s=time.perf_counter()-started, score=risk, by_bank=typical, aux=independent,
                      loss=np.mean(costs, axis=0).tolist() if costs else None, throughput=speed)
        history.append(record)
        checkpoint = dict(format=ja.FORMAT, proof=provenance, step=i, table=torch.from_numpy(model.table),
                          architecture=parent["architecture"], network=network.state_dict())
        if risk < best:
            best = risk
            jt.write(out/"best.pt", checkpoint, weights=True)
            report.update(best_step=i, best=risk, sha256=sha256(out/"best.pt"))
        jt.write(out/"report.json", report)
        print(i, "combined", round(risk, 5), "score", [round(t["mean"], 4) for t in typical.values()],
              "vowels", [round(v["model"]["summary"]["mae_db"], 3) for v in independent.values()],
              "time", round(record["elapsed_s"], 1), flush=True)
        costs.clear()
        seconds.clear()
    if proof(args) != provenance:
        raise ValueError("Source or training code changed while refining")
    return report


def verified(path, args):
    report = json.loads((path/"report.json").read_text(encoding="utf8"))
    model, signature = ja.Prior.load(path/"best.pt", args.field, args.device)
    if (signature != proof(args) or signature != report["proof"]
            or report["history"][-1]["step"] != report["settings"]["steps"]
            or sha256(path/"best.pt") != report["sha256"]
            or report["best_step"] != min(report["history"], key=lambda x:x["score"])["step"]):
        raise ValueError("Incomplete refinement or changed data, model or recipe")
    return model, report


def common(ap):
    for k in ("data", "field", "parent", "timing", "tuner", "nit", "pjs", "vowels", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--length", type=int, default=192)
    parser.add_argument("--seed", type=int, default=7849)
    parser.add_argument("--aux-count", type=int, default=24)
    parser.add_argument("--predicted", type=int, choices=range(5), default=3,
                        help="Use predicted timing on this many batches out of every four")
    parser.add_argument("--lr", type=float, default=.00045)
    parser.add_argument("--aux", type=float, default=.6)
    args = parser.parse_args()
    if (min(args.batch, args.aux_count, args.steps, args.interval) < 1 or not 0. < args.lr <= .01
            or not 0. <= args.aux <= 10. or args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve())
            for p in (args.data, args.parent, args.nit, args.pjs))):
        parser.error("Use positive training settings and a new folder outside the inputs")
    fit(args)
