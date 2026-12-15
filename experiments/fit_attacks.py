"""Fit first-onset and first-nucleus timing from notes, then test a fixed artifact."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import performance_data as corpus
from utvocal.articulation import Mora, Timing, INITIALS, NUCLEI, SAMPLES_PER_MS, design, project
from utvocal.pretrain import nitech
from utvocal.provenance import sha256


@dataclass(frozen=True)
class Attacks:
    key: str
    items: tuple
    truth: np.ndarray
    multi: int

    @property
    def start(self):
        return np.array([r.start for r in self.items])[:, None]

    def residual_ms(self):
        return (self.truth-self.start)/SAMPLES_PER_MS


def attacks(song):
    """Only the first CV per notated span. Trailing closures, breath or syllables are ignored."""
    items, truth = [], []
    multi = 0
    key = lambda p:(p.score_start, p.score_stop, p.midi)
    for (start, end, midi), phones in groupby(song.phones, key=key):
        if midi is None:
            continue
        seq = list(phones)
        vowels = [i for i, x in enumerate(seq) if x.symbol in NUCLEI]
        if not vowels or vowels[0] > 1:
            raise ValueError(f"Unexpected note onset in {song.key}")
        multi += len(vowels) > 1
        initial = seq[0].symbol if vowels[0] else ""
        vowel = seq[vowels[0]]
        items.append(Mora(start, end, midi, initial, vowel.symbol))
        truth.append((seq[0].start, vowel.start))
    return Attacks(song.key, tuple(items), np.array(truth, dtype=np.int64), multi)


def fit(rows, ridge, huber, steps=12):
    """Learn deviations within a song, excluding any song-wide performance delay."""
    if not rows or min(ridge, huber, steps) <= 0:
        raise ValueError("Empty training set or nonpositive regression parameters")
    ref = reference(rows)
    medians = np.array([ref.get(k, ref["other"])[:2] for k in INITIALS])
    inputs, targets = [], []
    for song in rows:
        dev = song.residual_ms()-medians[[INITIALS.index(m.initial) for m in song.items]]
        features = design(song.items)
        inputs.append(features-features.mean(0))
        targets.append(dev-np.median(dev, axis=0))
    x = np.vstack(inputs)
    y = np.vstack(targets)
    balance = np.concatenate([np.full(len(s.items), 1/len(s.items)) for s in rows])
    balance /= balance.mean()
    penalty = ridge*np.eye(x.shape[1])
    maps = []
    for target in y.T:
        weight = balance
        for _ in range(steps):
            a = x.T*weight
            w = np.linalg.solve(a @ x+penalty, a @ target)
            weight = balance*np.minimum(1., huber/np.maximum(1.e-8, abs(target-x@w)))
        maps.append(w)
    return Timing(np.stack(maps, axis=1), medians)


def reference(rows):
    by_phone = defaultdict(list)
    for song in rows:
        for mora, obs in zip(song.items, song.residual_ms()):
            ending = [obs[0], obs[1], obs[1]-obs[0]]
            by_phone[mora.initial].append(ending)
            if mora.initial:
                by_phone["other"].append(ending)
    if "other" not in by_phone or "" not in by_phone:
        raise ValueError("Need both direct vowels and consonant onsets in the training set")
    return {p:np.median(y, 0).tolist() for p, y in by_phone.items()}


def estimates(items, ref, context):
    # No oracle alignment or predicted pitch curve is used for any baseline.
    starts = np.array([m.start for m in items])[:, None]
    median = np.array([ref.get(m.initial, ref["other"]) for m in items])
    aligned = np.stack((-median[:, 2], np.zeros(len(items))), 1)
    return dict(beat=np.repeat(starts, 2, axis=1),
                aligned=project(items, aligned), typical=project(items, median[:, :2]),
                context=context.predict(items))


def measure(song, prediction):
    delta = (prediction-song.truth)/SAMPLES_PER_MS
    mae = abs(delta)
    initial = np.array([bool(m.initial) for m in song.items])
    length = abs(delta[:, 1]-delta[:, 0])
    return dict(mean_ms=float(mae.mean()), onset_ms=float(mae[:, 0].mean()),
                vowel_ms=float(mae[:, 1].mean()), vowel_bias_ms=float(delta[:, 1].mean()),
                duration_ms=float(length[initial].mean()) if initial.any() else None,
                both_30=int((mae.max(1) <= 30).sum()), both_60=int((mae.max(1) <= 60).sum()),
                vowel_over_100=int((mae[:, 1] > 100).sum()))


def evaluate(rows, ref, model):
    answers = defaultdict(dict)
    for r in rows:
        for name, pred in estimates(r.items, ref, model).items():
            answers[name][r.key] = measure(r, pred)
    aggregate = {}
    for arm, records in answers.items():
        stats = {}
        for k in next(iter(records.values())):
            values = [row[k] for row in records.values() if row[k] is not None]
            stats[k] = ((float(np.mean(values)) if values else None) if k.endswith("_ms")
                        else sum(values))
        aggregate[arm] = stats
    return dict(n=sum(len(x.items) for x in rows), multi=sum(x.multi for x in rows),
                summary=aggregate, per_song=answers)


def run(data, out, frozen=None):
    if out.exists() or out.resolve().is_relative_to(data.resolve()):
        raise ValueError("Use a new output directory outside the song data")
    info = dict(panel=sha256(data/"index.json"), splits=corpus.split(), credit=nitech.CREDIT)
    out.mkdir(parents=True)
    if frozen is None:
        train = list(map(attacks, corpus.read(data, "train")))
        valid = list(map(attacks, corpus.read(data, "valid")))
        candidates = {}
        for ridge in (3., 18., 60., 180.):
            for huber in (12., 35.):
                model = fit(train, ridge, huber)
                scores = [measure(s, model.predict(s.items))["mean_ms"] for s in valid]
                candidates[ridge, huber] = float(np.mean(scores)), model
        best = min(candidates, key=lambda k:candidates[k][0])
        model = candidates[best][1]
        ref = reference(train)
        path = out/"timing.json"
        model.save(path, dict(**info, medians=ref, ridge=best[0], huber=best[1]))
        info.update(validation_grid=[dict(ridge=r, huber=h, mean_ms=v[0])
                                     for (r, h), v in candidates.items()], chosen=best)
        rows, split = valid, "valid"
    else:
        path = frozen
        provenance = json.loads(path.read_text(encoding="utf8"))["provenance"]
        if any(provenance[k] != v for k, v in info.items()):
            raise ValueError("Wrong timing reference or song split")
        model = Timing.load(path)
        ref = provenance["medians"]
        rows, split = list(map(attacks, corpus.read(data, "test"))), "test"
    result = evaluate(rows, ref, model)
    report = dict(**info, model=sha256(path), split=split, **result)
    with (out/"scores.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    result = run(args.data, args.out, args.frozen)
    print(result["split"], result.get("chosen"), result["n"], "notes", result["multi"], "multi")
    for arm, data in result["summary"].items():
        print(arm, {k:round(x, 3) if x is not None else x for k, x in data.items()})
