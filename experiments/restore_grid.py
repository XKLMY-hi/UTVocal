"""Can a high-grid measurement explain the low-register vowel deficit?

Training uses only paired measurements from 13 training singers. Compare
a grid change on *one* recording with recordings of an upper register.
Evaluation uses an independent task (arpeggios to scales) at fixed pitches.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import exact_octave as ext, measure_tract as mt
from utvocal.joint import tract as tr
from utvocal.provenance import sha256


LOW_MAX = 72
MODES = ("pitch", "blind", "labeled")
LAMBDA = (1., 10., 100., 1000.)


@dataclass(frozen=True)
class Panel:
    rows: list
    data: dict
    split: str

    @property
    def notes(self):
        return np.asarray([r["note"] for r in self.rows])

    @property
    def singers(self):
        return np.asarray([r["singer"] for r in self.rows])

    @property
    def vowels(self):
        return np.asarray([tr.VOWELS.index(r["vowel"]) for r in self.rows])

    @property
    def low(self):
        return np.array([r["group"] <= LOW_MAX for r in self.rows])

    def observations(self, which):
        x = self.data
        if which == "even":
            return x["even"], tr.zero_gain(x["lines"][:, 1::2]), self.notes
        if which == "upper":
            return x["full"], tr.zero_gain(x["lines"][:, :6]), self.notes-12.
        raise ValueError("Unknown observation")

    @classmethod
    def load(cls, path, split):
        rows, x, _ = ext.read(path, split)
        return cls(rows, x, split)


def basis(envelope, lines, notes, vowel, mode):
    """Use only the visible even lines and the known register. Optional vowel token."""
    n = len(notes)
    if (mode not in MODES or notes.shape != (n,) or vowel.shape != (n,)
            or lines.shape != (n, 6) or envelope.shape != (n, tr.N)
            or np.any(vowel < 0) or np.any(vowel >= tr.K)):
        raise ValueError("Expected one high-grid input per requested lower note")
    grid = tr.weights(np.arange(42., 75., 3.), notes)
    labels = np.eye(tr.K)[vowel]
    u = np.column_stack((envelope, lines))/.30
    x = [np.ones((n, 1)), grid]
    if mode != "blind":
        x.append((labels[:, :, None]*grid[:, None]).reshape(n, -1))
    if mode != "pitch":
        x += [u, (u[:, :, None]*tr.design(notes)[:, None]).reshape(n, -1)]
    if mode == "labeled":
        x.append((labels[:, :, None]*u[:, None]).reshape(n, -1))
    a = np.concatenate(x, axis=1)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite features")
    return a


def interpolate(lines):
    """Relative H1, H3, ..., H11 estimates from H2, H4, ..., H12."""
    return np.column_stack((lines[:, 0], .5*(lines[:, :-1]+lines[:, 1:])))


def assemble(panel, mode):
    if panel.split != "train" or set(panel.singers) != set(ext.ds.allowed("train")):
        raise ValueError("Only training singers may estimate missing-partial priors")
    mask = panel.low
    env, even, notes = panel.observations("even")
    design = basis(env, even, notes, panel.vowels, mode)
    y = np.column_stack((panel.data["full"], panel.data["lines"][:, ::2]))
    if mode != "pitch":
        y -= np.column_stack((env, interpolate(even)))
    return design[mask], y[mask], panel.singers[mask]


def fit(x, y, groups, penalty):
    if penalty <= 0. or not len(groups) or len(groups) != len(x) or len(y) != len(x):
        raise ValueError("Need independent groups and a positive regularizer")
    _, i, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1./counts[i]
    weights /= weights.mean()
    a = x.T*weights
    lhs = a@x+np.eye(x.shape[1])*penalty
    return np.linalg.solve(lhs, a@y)


def select(panel, mode):
    x, y, identities = assemble(panel, mode)
    names = np.array(sorted(set(identities)))
    records = []
    for penalty in LAMBDA:
        errors = []
        for f in range(4):
            query = np.isin(identities, names[f::4])
            w = fit(x[~query], y[~query], identities[~query], penalty)
            diff = abs(x[query]@w-y[query])*tr.DB
            for name in names[f::4]:
                same = diff[identities[query] == name]
                errors.append([same[:, :tr.N].mean(), same[:, tr.N].mean(), same[:, tr.N+1:].mean()])
        mae, first, others = np.mean(errors, axis=0)
        records.append(dict(penalty=penalty, mae=float(mae), first=float(first), others=float(others)))
    best = min(records, key=lambda r:r["mae"])
    return fit(x, y, identities, best["penalty"]), dict(chosen=best, candidates=records)


def estimate(weights, mode, envelope, lines, notes, vowel):
    y = basis(envelope, lines, notes, vowel, mode)@weights
    if mode != "pitch":
        y += np.column_stack((envelope, interpolate(lines)))
    return mt.bound(y[:, :tr.N]), y[:, tr.N:]


def average(groups, x):
    return np.mean([x[groups == s].mean(0) for s in np.unique(groups)], axis=0)


def low_trials(panel, weights):
    x = panel.data
    mask = panel.low
    h = x["lines"][:, ::2]
    inputs = panel.observations("even")
    members = panel.singers[mask]
    losses = {}
    candidates = {k:(x[k], None) for k in ("current", "no1", "keep1", "odd")}
    candidates["even"] = (x["even"], interpolate(inputs[1]))
    for mode in MODES:
        candidates[mode] = estimate(weights[mode], mode, *inputs, panel.vowels)
    for tag, (out, hidden) in candidates.items():
        e = abs(x["full"][mask]-out[mask])*tr.DB
        error = e.mean(1)
        record = dict(mae=float(average(members, error)), observations=len(e), singers=len(set(members)))
        if hidden is not None:
            d = abs(hidden[mask]-h[mask])*tr.DB
            record.update(first=float(average(members, d[:, 0])), rest=float(average(members, d[:, 1:]).mean()))
        record["vowels"] = {}
        for j, v in enumerate(tr.VOWELS):
            ids = panel.vowels[mask] == j
            record["vowels"][v] = float(average(members[ids], error[ids]))
        losses[tag] = record
    return losses


def cells(panel):
    ref, target = ext.ds.TASKS
    links = defaultdict(list)
    for i, r in enumerate(panel.rows):
        links[r["singer"], r["task"], r["group"], r["vowel"]].append(i)
    for singer in sorted(set(panel.singers)):
        for note in ext.ds.ANCHORS:
            if note > LOW_MAX:
                continue
            a, b, c = ([links[singer, task, midi, v] for v in tr.VOWELS]
                       for task, midi in ((ref, note), (ref, note+12), (target, note)))
            if all(a) and all(b) and all(c):
                hold = {panel.rows[i]["source"] for row in c for i in row}
                seen = {panel.rows[i]["source"] for row in a+b for i in row}
                if seen & hold:
                    raise ValueError("Shared source between arpeggios and scales")
                yield singer, note, a, b, c


def independent(panel, weights, field):
    x = panel.data
    if panel.split not in ("valid", "test"):
        raise ValueError("Only evaluate other singers")

    def gathered(data, groups):
        return np.asarray([data[ids].mean(0) for ids in groups])

    guesses = {k:x[k] for k in ("full", "even", "no1", "keep1", "odd")}
    upper = {"actual":x["full"]}
    for mode in MODES:
        guesses[mode] = estimate(weights[mode], mode, *panel.observations("even"), panel.vowels)[0]
        upper["upper_"+mode] = estimate(weights[mode], mode, *panel.observations("upper"), panel.vowels)[0]
    trials = []
    for name, note, src, real, dst in cells(panel):
        truth = gathered(x["full"], dst)
        estimates = {tag:gathered(y, src) for tag, y in guesses.items()}
        estimates.update({tag:gathered(y, real) for tag, y in upper.items()})
        source = gathered(panel.notes, real)
        profile = field.collect(source, np.arange(tr.K), estimates["actual"])
        estimates["upper_field"] = mt.bound(field.predict(note, np.arange(tr.K), field.solve(profile)))
        measures = {}
        for tag, z in estimates.items():
            distance = abs(z[:, None]-truth[None, :]).mean(-1)*tr.DB
            target = distance.diagonal()
            runner = np.where(np.eye(tr.K, dtype=bool), np.inf, distance).min(1)
            measures[tag] = dict(error=target.tolist(), margin=(runner-target).tolist(),
                                 correct=(target < runner).astype(int).tolist(),
                                 prediction=np.argmin(distance, axis=1).tolist())
        trials.append(dict(singer=name, register=note, systems=measures))
    if not trials:
        raise ValueError("No complete octave matches")
    groups = np.array([r["singer"] for r in trials])
    stats = {}
    for tag in trials[0]["systems"]:
        values = {k:np.array([r["systems"][tag][k] for r in trials]) for k in ("error", "margin", "correct")}
        system = {k:average(groups, v).tolist() for k, v in values.items()}
        system.update(mae=float(np.mean(system["error"])), accuracy=float(np.mean(system["correct"])),
                      hits=values["correct"].sum(axis=0).tolist())
        stats[tag] = system
    return dict(singers=len(set(groups)), cells=len(trials), windows=tr.K*len(trials), systems=stats, rows=trials)


def run(args):
    proof = dict(input=sha256(args.data), field=sha256(args.field), study=sha256(Path(__file__)),
                 helper=sha256(Path(mt.__file__)), levels=LOW_MAX)
    field, fit_proof = tr.Field.load(args.field)
    with np.load(args.data, allow_pickle=False) as f:
        manifest = json.loads(f["info"].item())
    if (not field.harmonic or "additions" in fit_proof
            or fit_proof["training_singers"] != sorted(ext.ds.allowed("train"))
            or fit_proof["panel"] != manifest["proof"]["panels"][0]):
        raise ValueError("Use the original harmonic (non-Japanese) model")
    training = Panel.load(args.data, "train")
    weights, choices = {}, {}
    for mode in MODES:
        weights[mode], choices[mode] = select(training, mode)
    if args.split == "test":
        info = json.loads(args.valid.read_text(encoding="utf8"))
        if info["proof"] != proof or info["split"] != "valid" or choices != info["cv"]:
            raise ValueError("Use the same studies after validation")
    panel = Panel.load(args.data, args.split)
    if {r["source"] for r in training.rows} & {r["source"] for r in panel.rows}:
        raise ValueError("Test recordings must not be shared")
    return dict(proof=proof, split=args.split, cv=choices, direct=low_trials(panel, weights),
                independent=independent(panel, weights, field),
                valid=sha256(args.valid) if args.valid else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "field"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--split", choices=("valid", "test"), required=True)
    p.add_argument("--valid", type=Path)
    args = p.parse_args()
    if args.out.exists() or (args.split == "test") != bool(args.valid):
        p.error("Use a new report and provide validation before test")
    report = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False, ensure_ascii=False)
    print("singers", report["independent"]["singers"], "cells", report["independent"]["cells"])
    for name, item in report["independent"]["systems"].items():
        print(name, round(item["mae"], 3), round(item["accuracy"], 4), item["hits"])
