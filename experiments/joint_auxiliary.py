"""A disjoint reference-vowel task for the acoustic model, with no invented timing labels.

A short isolated vowel on a nominal note supplies only context. Compare
the average prediction at its center to actual stable 80 ms observations
from a different task and register. Do not supervise dynamics, absolute
levels, note transitions or phonation timing from these observations.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from experiments import frequency_data as fd, measure_tract as ev, singer_data as ds
from utvocal.dsp import HOP
from utvocal.joint import acoustics as ja, sequence as seq, tract as tr
from utvocal.joint.recordings import Phone


N = 64
MIDDLE = slice((N-ds.WINDOW)//2, (N+ds.WINDOW)//2)
IDS = np.arange(tr.K)


def context(vowel, note):
    return seq.encode((Phone(tr.VOWELS[vowel], 0, N*HOP),), [int(note)], N)


@dataclass(frozen=True)
class Episodes:
    singer: np.ndarray
    vowel: np.ndarray
    source: np.ndarray
    note: np.ndarray
    full: np.ndarray
    hidden: np.ndarray
    actual: np.ndarray

    def __post_init__(self):
        n = len(self.singer)
        if (not n or self.actual.shape != (n, ds.WIDTH)
                or self.full.shape != (n, tr.N) or self.hidden.shape != (n, tr.N)
                or not all(np.isfinite(x).all() for x in (self.full, self.hidden, self.actual))
                or self.note.shape != (n,) or self.source.shape != (n,) or self.vowel.shape != (n,)
                or np.any(self.note == self.source) or np.any(self.vowel < 0) or np.any(self.vowel >= tr.K)):
            raise ValueError("Invalid cross-register auxiliary episodes")

    def weights(self):
        count = np.bincount(self.singer)
        values = 1./count[self.singer]
        return values/values.sum()


def episodes(field, groups, *, reverse=False):
    rows = []
    for idx, (singer, pair) in enumerate(sorted(groups.items())):
        directions = (pair, pair[::-1]) if reverse else (pair,)
        start = len(rows)
        for src, dst in directions:
            if src is dst or src.name != singer or dst.name != singer:
                raise ValueError("Use distinct arpeggio and scale recordings per singer")
            for a in src.complete:
                evidence = field.collect(src.pitch[a], IDS, src.env[a])
                full, hidden = field.all_masks(evidence)
                for b in dst.complete:
                    if a == b:
                        continue
                    note = ds.ANCHORS[b]
                    # Project only the requested row onto the target's grid.
                    op = tr.operator(note, harmonic=field.harmonic)
                    for v in range(tr.K):
                        rows.append((idx, v, ds.ANCHORS[a], note, op@full[v], op@hidden[v],
                                     dst.values[b, v]))
        if len(rows) == start:
            raise ValueError("No complete disjoint register pairs")
    return Episodes(*(np.asarray(column) for column in zip(*rows, strict=True)))


class Auxiliary:
    def __init__(self, projection, table, groups, split, *, seed=7501):
        if set(groups) != set(ds.allowed(split)):
            raise ValueError("Use exactly the declared singer partition")
        self.split = split
        self.names = tuple(sorted(groups))
        self.seed = seed
        self.tasks = episodes(projection.field, groups, reverse=split == "train")
        self.probability = self.tasks.weights()
        self.stem = ja.table_check(table)[seq.FIRST+self.tasks.vowel, 2:].copy()
        self.stem[:, :tr.N] = projection.mean[self.tasks.note, self.tasks.vowel]
        self.tokens = np.asarray([context(v, 60).tokens for v in IDS])
        self.x = context(0, 60).features

    def draw(self, step, count):
        if self.split != "train" or step < 1 or count < 1:
            raise ValueError("Optimization requires training singers")
        rng = np.random.default_rng([self.seed, step, 991])
        return (rng.choice(len(self.tasks.note), size=count, p=self.probability),
                rng.random(count) < .30)

    def batch(self, ids, hidden, device):
        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(value, device=device, dtype=dtype)

        p = self.tasks
        delta = np.where(np.asarray(hidden)[:, None], p.hidden[ids], p.full[ids])
        baseline = self.stem[ids].copy()
        baseline[:, :tr.N] += delta
        inputs = (tensor(self.tokens[p.vowel[ids]], torch.long),
                  tensor(self.x)[None].expand(len(ids), -1, -1),
                  tensor(p.note[ids], torch.long)[:, None].expand(-1, N),
                  tensor(delta)[:, None].expand(-1, N, -1))
        return inputs, tensor(baseline), tensor(p.actual[ids]), tensor(ja.SCALE[2:])

    def loss(self, model, step, count, device):
        ids, hidden = self.draw(step, count)
        inputs, baseline, actual, scale = self.batch(ids, hidden, device)
        residual = model(*inputs)[:, MIDDLE, 2:].mean(1)
        error = F.smooth_l1_loss(residual, (actual-baseline)/scale, beta=.40, reduction="none")
        return 1.8*error[:, :tr.N].mean()+error[:, tr.N:-4].mean()+.25*error[:, -4:].mean()

    @torch.inference_mode()
    def evaluate(self, model, device, chunk=96):
        if model.training or self.split == "train":
            raise ValueError("Measure validation or held singers using evaluation mode")
        result = {}
        for hidden in (False, True):
            predictions, templates = [], []
            for start in range(0, len(self.tasks.note), chunk):
                ids = np.arange(start, min(start+chunk, len(self.tasks.note)))
                inputs, base, _, scale = self.batch(ids, np.full(len(ids), hidden), device)
                residual = model(*inputs)[:, MIDDLE, 2:].mean(1)
                predictions.append((base+residual*scale).cpu().numpy())
                templates.append(base.cpu().numpy())
            result["hidden" if hidden else "full"] = {
                "prior":self.evaluate_rows(np.vstack(templates)),
                "model":self.evaluate_rows(np.vstack(predictions))}
        return result

    def evaluate_rows(self, predictions):
        tasks = self.tasks
        summary, detail = {}, {}
        if not np.array_equal(tasks.vowel.reshape(-1, tr.K), np.tile(IDS, (len(tasks.vowel)//tr.K, 1))):
            raise ValueError("Expected a complete five-vowel trial grid")
        for i, name in enumerate(self.names):
            selected = np.flatnonzero(tasks.singer == i)
            key = np.column_stack((tasks.source[selected], tasks.note[selected]))[::tr.K]
            actual = tasks.actual[selected, :tr.N].reshape(-1, tr.K, tr.N)
            guess = ev.bound(predictions[selected, :tr.N]).reshape(-1, tr.K, tr.N)
            metrics = ev.score(key, actual, guess)
            m = metrics["all"]
            detail[name] = dict(mae_db=m["mae_db"], accuracy=m["accuracy"],
                                source_sd_db=m["source_sd_db"], total=m["total"])
        for k in ("mae_db", "accuracy", "source_sd_db"):
            summary[k] = float(np.mean([x[k] for x in detail.values()]))
        return dict(summary=summary, detail=detail)


def make(path, projection, table, split, *, seed=7501):
    groups = fd.read_vocal(path, split)
    return Auxiliary(projection, table, groups, split, seed=seed)
