"""Compare sparse voice calibration against parallel performances of one written score.

A one-per-vowel reference set comes only from separate support songs. This is a
local evaluation. No private profile, wave, fitted net or per-note shape is saved.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import acoustic_diagnostics as diag, fit_attacks, jsut_pairs as study, train_acoustic as train
from utvocal import analysis_v2 as ac, bank_timbre as bank, performance as perf, singer_prior as sp
from utvocal import vowel_profile as vp
from utvocal.articulation import NUCLEI
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.timbre import centered


DB = 100./np.log(10.)
MODES = ("bare", "warp1", "warp4", "warp5", "additive4", "additive5")
SHRINK = tuple(method+str(k) for method in ("pooled", "scalar", "filter") for k in (1, 4, 5))
LABELS = bank.VOWELS


@dataclass(frozen=True)
class Pair:
    key: str
    note: int
    pitch: int
    label: int
    sources: tuple

    @property
    def difference(self):
        return abs(self.sources[0].midi-self.sources[1].midi)*100.


def stable(song):
    """One stable 80 ms window inside the first annotated nucleus of each note."""
    times = song.frame_times()
    events = {}
    for p in song.phones:
        if p.midi is None or p.score_start in events or p.symbol not in tuple(LABELS+"N"):
            continue
        events[p.score_start] = None
        if p.symbol == "N":
            continue
        i, j = times.searchsorted([p.start, p.stop])
        lo = bank.stable(song.frames[i:j], max(0, p.start-i*HOP))
        if lo is None:
            continue
        start = int(lo+i)
        x = song.frames[start:start+bank.WINDOW]
        cents = x[:, ac.PITCH]
        midi = 69.+float(np.median(cents))/100.
        events[p.score_start] = bank.Reference(p.symbol, midi, x[:, ac.ENV].mean(0, dtype=float),
                                                song.source, start, bank.WINDOW,
                                                float(x[:, ac.STRENGTH].mean()), float(np.ptp(cents)))
    return events


def paired(a, b):
    if a.key != b.key or a.source == b.source:
        raise ValueError("Expect two independent singers on the same score")
    items = fit_attacks.attacks(a).items
    if items != fit_attacks.attacks(b).items:
        raise ValueError("Notated notes or lyrics differ")
    x, y = stable(a), stable(b)
    pairs = []
    for i, note in enumerate(items):
        left, right = x[note.start], y[note.start]
        if left is None or right is None:
            continue
        if left.vowel != right.vowel or left.vowel != note.nucleus:
            raise ValueError("Mismatched vowel")
        pairs.append(Pair(a.key, i, note.midi, LABELS.index(left.vowel), (left, right)))
    return pairs


def sample_support(groups, repeats, *, seed=6089):
    """Sample songs uniformly before positions. Never tune selection on query performance."""
    if repeats < 1 or any(g.key not in study.keys()["train"] for g in groups):
        raise ValueError("Use only independent support songs")
    pools = [{} for _ in LABELS]
    for g in groups:
        if g.difference <= 50.:
            pools[g.label].setdefault(g.key, []).append(g)
    if min(len(p) for p in pools) < len(LABELS):
        raise ValueError("Insufficient separate matched song recordings for all vowels")
    rng = np.random.default_rng(seed)
    selections = []
    for _ in range(repeats):
        used = set()
        selected = []
        for choices in pools:
            keys = sorted(set(choices)-used)
            song = keys[int(rng.integers(len(keys)))]
            available = choices[song]
            selected.append(available[int(rng.integers(len(available)))])
            used.add(song)
        selections.append(tuple(selected))
    return selections


@torch.inference_mode()
def shrinkage(models, refs, base, method, prior):
    """Apply frozen VocalSet gains to differences from the NIT acoustic prior.

    No coefficients are fit to the JSUT-song data. The neutral register for
    the optional frequency filter is MIDI 63, independent of source notes.
    """
    if method not in ("pooled", "scalar", "filter") or not isinstance(prior, sp.SingerPrior):
        raise ValueError("Use a frozen singer prior and a supported shrinkage method")
    measured = np.stack([r.envelope for r in refs])
    _, _, delta = vp.estimate(measured, base, method="additive")
    values = np.zeros((sp.K, sp.N))
    seen = np.zeros(sp.K, dtype=bool)
    for r, d in zip(refs, delta, strict=True):
        v = LABELS.index(r.vowel)
        if seen[v]:
            raise ValueError("Duplicate reference vowel")
        seen[v] = True
        values[v] = d
    avg = values.sum(0)/len(refs)
    shifts = np.tile(vp.GLOBAL*avg, (len(NUCLEI), 1))
    if method != "pooled":
        gains = prior.gains[seen.astype(int), len(refs)-1]
        update = gains[:, :1]*avg+gains[:, 1:]*values
        if method == "filter":
            if not isinstance(prior.model, sp.FrequencyFilter):
                raise ValueError("The correction uses a trained frequency filter")
            x = torch.tensor(values/sp.SIGMA, dtype=torch.float32)
            y = prior.model(x.expand(sp.K, -1, -1), torch.tensor(seen).expand(sp.K, -1),
                            torch.arange(sp.K), torch.full((sp.K,), 63.), torch.zeros(sp.K, dtype=torch.long))
            update += sp.SIGMA*y.numpy()
        for i, vowel in enumerate(LABELS):
            shifts[NUCLEI.index(vowel)] = update[i]
    return vp.Profile(models, tuple((r.vowel, r.source) for r in refs), 1., 1., shifts)


def profiles(voice, selections, modes=MODES, prior=None):
    cache = {}
    def prototype(ref):
        key = (round(ref.midi), ref.vowel)
        if key not in cache:
            cache[key] = vp.prototype(voice, ref.midi, ref.vowel)
        return cache[key]

    saved = {}
    for name in modes:
        if name == "bare":
            continue
        count = int(name[-1])
        result = []
        for support in selections:
            pair = []
            for singer in (0, 1):
                refs = [item.sources[singer] for item in support[:count]]
                base = np.stack([prototype(x) for x in refs])
                if name.startswith("scalar"):
                    pair.append(vp.Profile.from_pairs(voice.models, refs, base, method="scalar", prior=prior))
                elif name in SHRINK:
                    pair.append(shrinkage(voice.models, refs, base, name[:-1], prior))
                else:
                    pair.append(vp.Profile.from_pairs(voice.models, refs, base, method=name[:-1]))
            result.append(pair)
        saved[name] = result
    return saved


def predict(voice, song):
    items = fit_attacks.attacks(song).items
    plan, _ = train.plan_song(items, len(song.frames), voice.timing, voice.tuner)
    spans, nuclei = perf.segments(items, voice.timing.predict(items))
    return perf.Prediction(None, plan, voice.predict(plan), spans, nuclei)


def windows(plan, pairs):
    """Select predicted centers without looking at either recorded phone boundary."""
    selected = np.flatnonzero(plan.on & ~plan.consonant)
    indices = plan.index[selected]
    rows, positions = [], []
    for g in pairs:
        lo, hi = np.searchsorted(indices, [g.note, g.note+1])
        if hi-lo < bank.WINDOW:
            continue
        offset = lo+(hi-lo-bank.WINDOW)//2
        slots = selected[offset:offset+bank.WINDOW]
        if not (plan.vowels[slots] == g.label).all() or not (np.diff(slots) == 1).all():
            raise ValueError("Inconsistent predicted nucleus")
        rows.append(g)
        positions.append(slots)
    if not rows:
        raise ValueError("No paired nuclei at the requested duration")
    return rows, np.array(positions, dtype=np.int64)


def comparison(target, output):
    """Target [2,N,C], output [sets,2,N,C]. NIT first, unseen singer second."""
    if (target.ndim != 3 or target.shape[0] != 2 or output.shape[1:] != target.shape
            or not len(output) or not np.isfinite(target).all() or not np.isfinite(output).all()):
        raise ValueError("Parallel voice predictions must match both recordings")
    def win(delta):
        return (delta > 0.).astype(float)+.5*(delta == 0.)

    real = target[1]-target[0]
    change = output[:, 1]-output[:, 0]
    denom = np.linalg.norm(real, axis=-1)*np.linalg.norm(change, axis=-1)
    similarity = (real*change).sum(-1)/np.maximum(denom, 1.e-12)
    direct = abs(output-target).mean(-1)*DB
    swapped = abs(output[:, ::-1]-target).mean(-1)*DB
    margin = swapped-direct
    # Average correlated trials within each note before reporting the song.
    return dict(nit_db=direct[:, 0].mean(0), jsut_db=direct[:, 1].mean(0),
                jsut_gain=margin[:, 1].mean(0), jsut_win=win(margin[:, 1]).mean(0),
                assignment=win(margin.mean(1)).mean(0), advantage=margin.mean((0, 1)),
                direction=similarity.mean(0), contrast=abs(change).mean((0, 2))*DB,
                real_contrast=abs(real).mean(-1)*DB)


def summarize(cases, labels, match):
    results = {}
    for key, mask in dict(all=np.ones(len(labels), bool), matched=match,
                          missing_o=match & (labels == LABELS.index("o"))).items():
        if not mask.any():
            continue
        results[key] = dict(n=int(mask.sum()), systems={
            arm:{k:float(v[mask].mean()) for k, v in values.items()} for arm, values in cases.items()})
    return results


def macro(records):
    result = {}
    for name in ("all", "matched", "missing_o"):
        subset = [d[name] for d in records.values() if name in d]
        if not subset:
            continue
        table = {}
        for arm, metrics in subset[0]["systems"].items():
            table[arm] = {k:float(np.mean([s["systems"][arm][k] for s in subset])) for k in metrics}
            table[arm]["jsut_better_songs"] = sum(s["systems"][arm]["jsut_db"] < s["systems"]["bare"]["jsut_db"]
                                                    for s in subset)
        result[name] = dict(songs=len(subset), n=sum(d["n"] for d in subset), systems=table)
    return result


def vowels(gallery, output, labels, midi, active):
    table = gallery.templates(midi, "register")
    distance = abs(output[:, :, None]-table).mean(-1)
    ok = (distance == distance.min(-1, keepdims=True)).sum(-1) == 1
    return ((distance.argmin(-1) == labels) & ok & active).mean(0)


def evaluate(voice, profiles, gallery, source, other):
    measures = {}
    both = paired(source, other)
    pred = predict(voice, source)
    rows, idx = windows(pred.plan, both)
    labels = np.array([row.label for row in rows])
    midi = np.array([row.pitch for row in rows])
    same = np.array([row.difference <= 50. for row in rows])
    target = centered(np.stack([[r.sources[s].envelope for r in rows] for s in (0, 1)]))
    active = (pred.controls[idx, ac.STRENGTH].mean(1) >= .5) & (
        pred.controls[idx, ac.LEVEL].mean(1) >= np.log(.008)/5)
    def extract(p):
        return centered(p.controls[idx, ac.ENV].mean(1))

    neutral = extract(pred)
    for key in ("bare", *profiles):
        if key == "bare":
            responses = np.stack([neutral, neutral])[None]
        else:
            responses = np.stack([[extract(q.apply(voice, pred)) for q in pair] for pair in profiles[key]])
        results = comparison(target, responses)
        results["jsut_vowel"] = vowels(gallery, responses[:, 1], labels, midi, active)
        results["jsut_real_vowel"] = vowels(gallery, target[1:2], labels, midi, True)
        measures[key] = results
    scores = summarize(measures, labels, same)
    return dict(stable=len(both), evaluated=len(rows), predicted_active=int(active.sum()), **scores)


def run(a):
    voice = perf.PairedVoice(a.frame, a.temporal, a.timing, a.tuner)
    if voice.proof["panel"] != sha256(a.scores/"index.json"):
        raise ValueError("Wrong score priors")
    train_rows = list(study.read(a.data, a.scores, "train"))
    support = [g for left, right, _ in train_rows for g in paired(left, right)]
    sets = sample_support(support, a.repeats)
    prior = sp.SingerPrior.load(a.singer_prior)[0] if a.singer_prior else None
    banks = profiles(voice, sets, modes=a.arms, prior=prior)
    # Only the evaluation classifier sees this bigger set. Prediction sees
    # the selected 1, 4 or 5 clips, each containing one 80 ms measurement.
    gallery = diag.Gallery([b for _, b, _ in train_rows])
    known = {r.source for g in support for r in g.sources}
    results = {}
    for source, other, _ in study.read(a.data, a.scores, a.split):
        if source.source in known or other.source in known:
            raise ValueError("Support/query overlap")
        scores = evaluate(voice, banks, gallery, source, other)
        results[source.key] = scores
        print(source.key, scores["stable"], scores["matched"]["n"],
              {k:round(v["jsut_db"], 3) for k, v in scores["matched"]["systems"].items()}, flush=True)
    return dict(script=sha256(Path(__file__)), calibration=sha256(Path(vp.__file__)), split=a.split,
                credit=study.CREDIT, inputs=sha256(a.data/"index.json"), models=voice.models,
                prior=sha256(a.singer_prior) if a.singer_prior else None,
                tuning=voice.proof["tuner"], timing=voice.proof["timing"], repeats=a.repeats,
                eligible_support=Counter(LABELS[q.label] for q in support if q.difference <= 50.),
                selections=[[[g.key, g.note] for g in trial] for trial in sets],
                gallery=gallery.sizes.tolist(), summary=macro(results), songs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scores", "frame", "temporal", "tuner", "timing", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--singer-prior", type=Path)
    parser.add_argument("--arms", nargs="+", choices=MODES[1:]+SHRINK, default=MODES[1:])
    args = parser.parse_args()
    if (args.repeats < 1 or args.out.exists() or len(set(args.arms)) != len(args.arms)
            or (set(args.arms).intersection(SHRINK) and args.singer_prior is None)
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data, args.scores))):
        parser.error("Use a fresh report path outside the inputs and positive repeats")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
