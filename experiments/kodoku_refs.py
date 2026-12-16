"""Disjoint-song vowel completion and reference-register sensitivity, no fitting.

Local noncommercial Kodoku evaluation only. Each reference is an 80 ms
observation from one annotated vowel. Multiple observations can share
a recording. Every target recording is excluded in its entirety.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import kodoku_data as kd, kodoku_generalization as general
from utvocal import analysis_v2 as ac, bank_timbre as bank, performance as perf
from utvocal import singer_prior as sp, vowel_profile as vp
from utvocal.articulation import NUCLEI
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.timbre import centered
from utvocal.vowel_prior import VOWELS


FORMAT = "utvocal.kodoku.reference_study.v1"
DB = 100/np.log(10.)
V = len(VOWELS)


@dataclass(frozen=True)
class Observation:
    song: str
    index: int
    register: int
    ref: bank.Reference

    @property
    def singer(self):
        return self.song.split("__")[0]


def observe(row, counts):
    """Single vote per ordinary written vowel, constrained by its LAB interval."""
    observed = []
    for i, e in enumerate(row.events):
        counts["notes"] += 1
        m = general.item(e)
        if m is None or m.nucleus not in VOWELS:
            continue
        counts["plain"] += 1
        label, start, end = e.nucleus
        first, stop = (start+HOP-1)//HOP, end//HOP
        if stop-first < bank.WINDOW:
            continue
        counts["long"] += 1
        offset = bank.stable(row.frames[first:stop], 0.)
        if offset is None:
            continue
        counts["stable"] += 1
        j = first+offset
        segment = row.frames[j:j+bank.WINDOW]
        pitch = segment[:, ac.PITCH]
        midi = 69+float(np.median(pitch))/100.
        register = int(round(midi/3.))*3
        if abs(midi-m.midi) > 1 or register not in sp.NOTES:
            continue
        counts["accepted"] += 1
        source = hashlib.sha256(f"{row.source}:{i}:{j}".encode()).hexdigest()
        ref = bank.Reference(label, midi, segment[:, ac.ENV].mean(0, dtype=float), source, j, bank.WINDOW,
                             float(segment[:, ac.STRENGTH].mean()), float(np.ptp(pitch)))
        observed.append(Observation(row.key, i, register, ref))
    return observed


def catalog(data):
    songs, counts = {}, Counter()
    for row in kd.read(data):
        songs[row.key] = observe(row, counts)
    return songs, dict(counts)


def partitions(songs):
    """Both directions of fixed two-fold evaluation. Hold out whole melodies per singer."""
    by_singer = defaultdict(lambda:defaultdict(list))
    for key in songs:
        singer, song = key.split("__")
        by_singer[singer][song.replace("_", "").lower()].append(key)
    for singer, groups in sorted(by_singer.items()):
        if len(groups) < 2:
            raise ValueError("Need distinct songs for every singer")
        order = sorted(groups, key=lambda s:hashlib.sha256(s.encode()).hexdigest())
        for fold in (0, 1):
            a = [key for i, name in enumerate(order) if i%2 == fold for key in groups[name]]
            b = [key for i, name in enumerate(order) if i%2 != fold for key in groups[name]]
            yield singer, fold, a, b


def cells(rows):
    table = defaultdict(list)
    for r in rows:
        table[r.register, r.ref.vowel].append(r)
    complete = {mid for mid in sp.NOTES if all((mid, v) in table for v in VOWELS)}
    return table, sorted(complete)


def supports(table, register):
    # Choose using reference-side pitch and periodicity alone. No envelope
    # distance to the target and no search across target recordings.
    def key(r):
        return (abs(r.ref.midi-register), -r.ref.strength, r.ref.pitch_range_cents, r.ref.source)
    return tuple(min(table[register, v], key=key).ref for v in VOWELS)


def targets(table, register):
    """Equal weight per song within a vowel and pitch bin."""
    y, n = [], []
    for v in VOWELS:
        obs = table[register, v]
        songs = defaultdict(list)
        for r in obs:
            songs[r.song].append(centered(r.ref.envelope))
        y.append(np.mean([np.mean(x, axis=0) for x in songs.values()], axis=0))
        n.append(len(obs))
    return np.stack(y), n


def panels(songs):
    for singer, fold, a, b in partitions(songs):
        src, src_ids = cells(r for key in a for r in songs[key])
        dst, dst_ids = cells(r for key in b for r in songs[key])
        if set(a) & set(b) or {r.ref.source for group in src.values() for r in group} & {
                r.ref.source for group in dst.values() for r in group}:
            raise ValueError("Support and query recordings must be disjoint")
        yield singer, fold, a, b, src, src_ids, dst, dst_ids


class Frozen:
    """Evaluate each configuration on the identical 5 x 32 grid."""
    def __init__(self, voice, prior):
        self.voice, self.prior = voice, prior
        self.prototypes = {}

    def baseline(self, midi, v):
        key = int(round(midi)), v
        if key not in self.prototypes:
            self.prototypes[key] = vp.prototype(self.voice, *key)
        return self.prototypes[key]

    def calibrate(self, refs, hidden):
        available = [r for r in refs if r.vowel != hidden]
        x = np.stack([self.baseline(r.midi, r.vowel) for r in available])
        profiles = {}
        for tag, prior in (("scalar", self.prior), ("warp", None), ("adaptive", self.prior)):
            profiles[tag] = vp.Profile.from_pairs(self.voice.models, available, x, method=tag, prior=prior)
        return profiles, self.prior.prepare(available)

    def predict(self, profiles, target):
        results = defaultdict(list)
        for j, v in enumerate(VOWELS):
            x = self.baseline(target, v)
            results["bare"].append(x)
            results["population"].append(centered(sp.at_note(self.prior.population[0], target)[j]))
            for n, hidden in ((4, v), (5, None)):
                bank_profiles, signature = profiles[hidden]
                for name, profile in bank_profiles.items():
                    pred = profile.shape(x, NUCLEI.index(v))
                    results[name+str(n)].append(centered(sp.bound(pred)))
                for name, neural in (("gains", False), ("filter", True)):
                    pred = self.prior.predict(signature, v, target, neural=neural)
                    results[name+str(n)].append(centered(pred))
        return {name:np.stack(y) for name, y in results.items()}


def distances(prediction, target):
    if prediction.shape != target.shape or prediction.shape != (V, len(ac.KNOTS)):
        raise ValueError("Expected a complete, register-matched vowel grid")
    return abs(prediction[:, None, :]-target[None, :, :]).mean(-1)*DB


def measures(prediction, target):
    d = distances(prediction, target)
    diag = d.diagonal()
    runner = np.min(np.where(np.eye(V, dtype=bool), np.inf, d), axis=-1)
    return dict(mae=float(diag.mean()), vowels=int((diag < runner).sum()),
                margin=float((runner-diag).mean()), per_vowel=diag.tolist(),
                hits=(diag < runner).astype(int).tolist())


def evaluate(songs, models):
    folds, rows, predictions, targets_by_fold = [], [], [], []
    for singer, fold, a, b, src, source_ids, dst, target_ids in panels(songs):
        folds.append(dict(singer=singer, fold=fold, references=a, queries=b,
                          sources=source_ids, targets=target_ids))
        for source in source_ids:
            refs = supports(src, source)
            profiles = {hidden:models.calibrate(refs, hidden) for hidden in (*VOWELS, None)}
            for target in target_ids:
                truth, votes = targets(dst, target)
                guesses = models.predict(profiles, target)
                row = dict(singer=singer, fold=fold, source=source, target=target, votes=votes,
                           systems={k:measures(y, truth) for k, y in guesses.items()})
                rows.append(row)
                predictions.append(guesses)
                targets_by_fold.append(truth)
    return folds, rows, predictions, targets_by_fold


def identity(rows, predicted, truth):
    """Swap banks at the exact same support and query registers in the same fold.

    For each vowel the paired test compares the total error of two assignments.
    A generic predictor should tie. Each singer can be compared to all other
    eligible singers controlling both MIDI bins. Never use a singer as its own rival.
    """
    matches = defaultdict(list)
    for i, row in enumerate(rows):
        matches[row["fold"], row["source"], row["target"]].append(i)
    result = []
    for (fold, source, target), group in matches.items():
        for n, i in enumerate(group):
            for j in group[n+1:]:
                a, b = rows[i]["singer"], rows[j]["singer"]
                if a == b:
                    raise ValueError("Duplicate register pair")
                metrics = {}
                for k, p in predicted[i].items():
                    q = predicted[j][k]
                    first, second = truth[i], truth[j]
                    def cost(x, y):
                        return abs(x-y).mean(-1)*DB
                    right = cost(p, first)+cost(q, second)
                    swapped = cost(p, second)+cost(q, first)
                    gap = (swapped-right)/2
                    win = .5+.5*np.sign(gap)
                    metrics[k] = dict(win=float(win.mean()), gap=float(gap.mean()))
                result.append(dict(a=a, b=b, fold=fold, source=source, target=target, systems=metrics))
    return result


def sensitivity(rows, predicted):
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        if r["source"] != r["target"]:
            grouped[r["singer"], r["fold"], r["target"]].append(i)
    results = []
    for (singer, fold, target), ids in grouped.items():
        if len(ids) < 2:
            continue
        metrics = {}
        for k in predicted[ids[0]]:
            z = np.stack([predicted[i][k] for i in ids])
            metrics[k] = dict(sd=float(z.std(0).mean()*DB))
        results.append(dict(singer=singer, fold=fold, target=target, sources=len(ids), systems=metrics))
    return results


def panel_summary(rows, predicate=lambda s, t:True):
    group = [r for r in rows if predicate(r["source"], r["target"])]
    if not group:
        return None
    def mean(key, metric):
        return general.cluster((r["singer"], r["systems"][key][metric]) for r in group).mean(axis=0)
    result = {}
    for k in group[0]["systems"]:
        def get(r, tag):
            return r["systems"][tag]["mae"]
        result[k] = dict(mae=float(mean(k, "mae")), vowel=float(mean(k, "vowels")/V),
                         margin=float(mean(k, "margin")), per_vowel=mean(k, "per_vowel").tolist(),
                         hits=mean(k, "hits").tolist(),
                         against_bare=general.compare(group, get, k, "bare"))
        result[k]["against_bare"]["cells"] = result[k]["against_bare"].pop("songs")
        if k[-1] in ("4", "5"):
            contrast = general.compare(group, get, k, "warp"+k[-1])
            contrast["cells"] = contrast.pop("songs")
            result[k]["against_warp"] = contrast
    return dict(cells=len(group), singers=len({r["singer"] for r in group}), systems=result)


def paired_summary(rows):
    if not rows:
        return None
    keys = {tuple(sorted((r["a"], r["b"]))) for r in rows}
    def mean(tag, metric):
        # Each singer pair votes once, regardless of common pitch range.
        return float(general.cluster((tuple(sorted((r["a"], r["b"]))), r["systems"][tag][metric])
                                     for r in rows).mean())
    return dict(cells=len(rows), pairs=len(keys), singers=len({s for pair in keys for s in pair}),
                systems={k:{m:mean(k, m) for m in ("win", "gap")} for k in rows[0]["systems"]})


def run(args):
    voice = perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner)
    prior, _ = sp.SingerPrior.load(args.prior)
    songs, counts = catalog(args.data)
    folds, rows, predicted, truth = evaluate(songs, Frozen(voice, prior))
    pairs = identity(rows, predicted, truth)
    sensitivity_rows = sensitivity(rows, predicted)
    variation = dict(cells=len(sensitivity_rows), singers=len({r["singer"] for r in sensitivity_rows}),
                     systems={k:float(general.cluster((r["singer"], r["systems"][k]["sd"])
                             for r in sensitivity_rows).mean()) for k in rows[0]["systems"]})
    matches = [x for x in pairs if abs(x["source"]-x["target"]) >= 6]
    inputs = dict(data=args.data/"index.json", timing=args.timing, tuner=args.tuner, prior=args.prior,
                  study=Path(__file__), **{module.__name__:Path(module.__file__) for module in
                  (bank, perf, sp, vp, kd, general)})
    return dict(format=FORMAT, credit=kd.CREDIT, inputs={k:sha256(p) for k, p in inputs.items()},
                models=voice.models, observations=counts, folds=folds,
                summary=dict(all=panel_summary(rows), same=panel_summary(rows, lambda s, t:s == t),
                             far=panel_summary(rows, lambda s, t:abs(s-t) >= 6),
                             octave=panel_summary(rows, lambda s, t:abs(s-t) >= 12)),
                identity=paired_summary(pairs), identity_far=paired_summary(matches),
                variation=variation, cases=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "frame", "temporal", "timing", "tuner", "prior", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        p.error("Use a new report outside the evaluation data")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["observations"])
    for tag, item in result["summary"].items():
        if item:
            print(tag, item["singers"], item["cells"])
            print({k:round(v["mae"], 3) for k, v in item["systems"].items()})
