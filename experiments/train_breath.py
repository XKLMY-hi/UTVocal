"""Fit score-only breathing proposals for vowels before connected notes.

Class targets come from independently aligned breath phones, not a rule on
sustain length. Calibrate the cost of false cuts out of fold by song.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments import aligned_cache as cache, joint_examples as ex, joint_scores as sc
from utvocal.dsp import SR
from utvocal.joint import phrasing as ph, sequence as seq
from utvocal.provenance import sha256


GRID = (.25, 1., 4., 16.)
THRESHOLDS = (.20, .30, .40, .50, .60, .70, .80)


@dataclass(frozen=True)
class Example:
    name: str
    singer: str
    split: str
    items: tuple
    lead: np.ndarray

    @property
    def labels(self):
        return self.lead > 0.

    def check(self):
        if (self.singer not in ex.TRAIN or self.split not in ("train", "valid", "test")
                or self.lead.shape != (len(self.items),) or not np.isfinite(self.lead).all()
                or (self.lead < 0).any() or (self.labels & ~ph.mask(self.items)).any()):
            raise ValueError("Invalid breath targets")


def labels(row, items):
    """Include a breath starting at least 80 ms before the next connected note."""
    live = ph.mask(items)
    begin = np.asarray([m.start for m in items])
    out = np.zeros(len(items))
    for q in row.phones:
        if seq.symbol(q.symbol) != seq.BREATH:
            continue
        i = begin.searchsorted(q.start, side="right")-1
        if i >= 0 and live[i] and items[i].end-q.start >= .080*SR:
            if out[i]:
                raise ValueError("Multiple breaths for a single note")
            out[i] = (items[i].end-q.start)/SR
    return out


def examples(args, split):
    out = []
    for singer in ex.TRAIN:
        scores, info = (sc.nit_inputs(args.nit, split) if singer == "nit"
                        else sc.pjs_inputs(args.pjs, split))
        rows = list(cache.read(args.data/singer, singer, split))
        if set(info) != {r.key for r in rows}:
            raise ValueError("Mismatched score and audio partitions")
        for row in rows:
            if row.key not in scores:
                if info[row.key].get("excluded") != "pitch_mismatch":
                    raise ValueError("Unexpected score exclusion")
                continue
            items = scores[row.key]
            data = Example(row.song, singer, row.split, items, labels(row, items))
            data.check()
            out.append(data)
    return out


def verify(rows):
    if ({r.singer for r in rows} != set(ex.TRAIN) or len({r.name for r in rows}) != len(rows)
            or any(r.split != "train" for r in rows)):
        raise ValueError("Train only on unique training songs in the two score cohorts")
    for row in rows:
        row.check()


def arrays(rows, mode):
    features, groups, labels, seconds, duration = [], [], [], [], []
    for r in rows:
        mask = ph.mask(r.items)
        features.append(ph.features(r.items, mode)[mask])
        labels.append(r.labels[mask])
        seconds.append(r.lead[mask])
        duration.extend((m.end-m.start)/SR for i, m in enumerate(r.items) if mask[i])
        groups.extend([r.name]*int(mask.sum()))
    x = np.vstack(features)
    return (np.column_stack((np.ones(len(x)), x)), np.hstack(labels), np.asarray(groups),
            np.hstack(seconds), np.asarray(duration))


def logistic(x, y, penalty):
    if not y.any() or y.all() or not 0. < penalty or not np.isfinite(x).all():
        raise ValueError("Need both breath outcomes and a positive L2 penalty")

    def cost(w):
        a = x@w
        prior = w*penalty
        prior[0] = 0.
        return np.logaddexp(0., np.where(y, -a, a)).sum()+.5*prior@w, x.T@(expit(a)-y)+prior

    w = np.zeros(x.shape[1])
    w[0] = np.log(y.sum()/(~y).sum())
    result = minimize(cost, w, method="L-BFGS-B", jac=True, options=dict(maxiter=2000, ftol=1.e-10))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Breath predictor did not converge")
    return result.x


def regression(times, duration):
    """Fit the time from a breath's start to the written next onset, in seconds."""
    use = times > 0.
    if use.sum() < 2:
        raise ValueError("Insufficient observed breath starts")
    x = np.column_stack((np.ones(use.sum()), duration[use]))
    y = times[use]
    weight = np.ones(len(y))
    for _ in range(12):
        w = np.linalg.solve((x.T*weight)@x+.01*np.eye(2), (x.T*weight)@y)
        weight = np.minimum(1., .06/np.maximum(abs(x@w-y), 1.e-8))
    return w


def metrics(y, p, threshold):
    take = p >= threshold
    if (y.shape != p.shape or y.dtype != bool or not len(y) or not np.isfinite(p).all()
            or np.any((p < 0.) | (p > 1.))):
        raise ValueError("Wrong prediction grid")
    tp = int((take & y).sum())
    fp = int((take & ~y).sum())
    fn = int((~take & y).sum())
    return dict(total=len(y), positive=int(y.sum()), correct=tp, extra=fp, missed=fn,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f05=5*tp/max(1, 5*tp+4*fp+fn), brier=float(np.mean((p-y)**2)))


def candidates(rows):
    verify(rows)
    folds = {}
    for s in ex.TRAIN:
        folds.update(ex.folded([r.name for r in rows if r.singer == s]))
    records = []
    for mode in ph.CONTEXTS:
        x, y, names, _, _ = arrays(rows, mode)
        group = np.asarray([folds[k] for k in names])
        for penalty in GRID:
            scores = np.full(len(y), np.nan)
            for j in range(ex.FOLDS):
                keep = group != j
                w = logistic(x[keep], y[keep], penalty)
                scores[~keep] = expit(x[~keep]@w)
            for threshold in THRESHOLDS:
                results = metrics(y, scores, threshold)
                records.append(dict(mode=mode, penalty=penalty, threshold=threshold, **results))
    # F0.5 gives extra cuts four times the cost of missed ones.
    return sorted(records, key=lambda r:(-r["f05"], r["brier"], -r["threshold"]))


def fit(rows, params):
    verify(rows)
    mode = params["mode"]
    x, y, _, times, duration = arrays(rows, mode)
    return ph.Model(mode, logistic(x, y, params["penalty"]), regression(times, duration), params["threshold"])


def evaluate(rows, model):
    if (not rows or len({r.split for r in rows}) != 1 or rows[0].split not in ("valid", "test")):
        raise ValueError("Only evaluate independent songs")
    result = {}
    for s in ex.TRAIN:
        group = [r for r in rows if r.singer == s]
        _, y, _, lead, duration = arrays(group, model.mode)
        prediction = np.hstack([model.probability(r.items)[ph.mask(r.items)] for r in group])
        errors = np.abs(np.clip(model.duration[0]+model.duration[1]*duration, .10, .60)-lead)
        result[s] = dict(scores=metrics(y, prediction, model.threshold),
                         one_second=metrics(y, (duration >= 1.).astype(float), .5),
                         offset_mae_ms=float(1000*errors[y].mean()) if y.any() else None)
    return result


def proof(args):
    return dict(data={s:sha256(args.data/s/"index.json") for s in ex.TRAIN},
                nit=sha256(args.nit/"index.json"), pjs=sc.pjs.SHA,
                trainer=sha256(Path(__file__)), code={m.__name__:sha256(Path(m.__file__)) for m in (ph, sc, ex)})


def fit_and_save(args):
    reference = proof(args)
    train, valid = examples(args, "train"), examples(args, "valid")
    if set(r.name for r in train) & set(r.name for r in valid):
        raise ValueError("Songs overlap")
    cv = candidates(train)
    model = fit(train, cv[0])
    validation = evaluate(valid, model)
    report = dict(proof=reference, songs={s:sorted(r.name for r in train if r.singer == s) for s in ex.TRAIN},
                  validation=validation, cross_validation=cv)
    print("selected", cv[0], "offset", model.duration, flush=True)
    print("validation", validation, flush=True)
    if proof(args) != reference:
        raise ValueError("Data or recipe changed")
    args.out.mkdir(exist_ok=False, parents=True)
    path = args.out/"breath.json"
    model.save(path, reference)
    report["model"] = sha256(path)
    with (args.out/"report.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "nit", "pjs", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve())
                                for p in (args.data, args.nit, args.pjs)):
        ap.error("Use a new directory outside the inputs")
    fit_and_save(args)
