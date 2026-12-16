"""Build disjoint reference banks and phone-aligned examples for Japanese singing."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from experiments import aligned_cache as cache, frequency_data as fd, japanese_field as jp
from utvocal.joint import acoustics as ja, sequence as seq, tract as tr
from utvocal.provenance import sha256


TRAIN = ("nit", "pjs")
EVALUATION = ("acv001",)
FOLDS = 4
NAMES = ("train", "valid", "test")


@dataclass(frozen=True)
class Example:
    singer: str
    song: str
    key: str
    split: str
    sequence: seq.Sequence
    frames: np.ndarray


@dataclass(frozen=True)
class Profile:
    singer: str
    songs: frozenset[str]
    bank: ja.Bank
    code: np.ndarray
    name: str
    counts: tuple[int, ...]


def folded(songs):
    if len(songs) < FOLDS or len(set(songs)) != len(songs):
        raise ValueError("Need distinct songs for cross-fitting")
    order = sorted(songs, key=lambda x:hashlib.sha256(("utvocal.bank.v1/"+x).encode()).digest())
    return {song:i%FOLDS for i, song in enumerate(order)}


def example(target):
    if (target.singer not in TRAIN+EVALUATION
            or (target.singer in TRAIN) != (target.clock == "written")
            or target.split not in NAMES):
        raise ValueError("Unsupported conditioning source")
    clock = seq.aligned(target.phones, target.notes, len(target.frames))
    return Example(target.singer, target.song, target.key, target.split, clock, target.frames)


def require_train(rows):
    if (not rows or {r.singer for r in rows} != set(TRAIN) or any(r.split != "train" for r in rows)
            or len({(r.singer, r.key) for r in rows}) != len(rows)):
        raise ValueError("Fit on the two designated training cohorts only")


def field_from(path, root):
    field, proof = tr.Field.load(path)
    if (not field.harmonic or set(proof["additions"]) != set(TRAIN) or proof["rate"] != .5
            or proof["trainer"] != sha256(Path(jp.__file__))):
        raise ValueError("Expected the frozen Japanese harmonic field")
    for s in TRAIN:
        allowed = sorted(k for k, part in cache.module(s).SPLIT.items() if part == "train")
        if (proof["additions"][s]["training"] != allowed
                or proof["additions"][s]["index"] != sha256(root/s/"index.json")):
            raise ValueError("Vowel prior uses a different split or preprocessing")
    return ja.Projection(field), proof


def all_evidence(projection, observations):
    """Normalize observation votes within a register, then cap each bin at one."""
    grid = fd.group(observations)
    a, v = np.where(grid.count > 0)
    # Give one independent bank example the same likelihood as Field.prepare.
    # Repeated clips at an identical pitch improve the estimate, not its weight.
    return projection.field.collect(grid.pitch[a, v], v, grid.env[a, v])


def profile(projection, observations, *, name="all", hidden=None):
    selected = [r for r in observations if r.vowel != hidden]
    data = all_evidence(projection, selected)
    if hidden is not None and (hidden not in range(tr.K) or data.count[hidden] != 0):
        raise ValueError("Hidden vowel entered the evidence")
    code = projection.field.solve(data)
    return Profile(selected[0].singer, frozenset(x.song for x in selected), projection.bank(code),
                   code, name, tuple(map(int, data.count)))


def single_layer(observations, nominal):
    if nominal not in fd.ds.ANCHORS:
        raise ValueError("Unknown reference register")
    result = []
    for v in range(tr.K):
        candidates = [x for x in observations if x.vowel == v and abs(x.note-nominal) < 1.5]
        if not candidates:
            raise ValueError("Incomplete vowel layer")
        result.append(min(candidates, key=lambda x:(abs(x.note-nominal), x.clip, x.frame)))
    return result


def profiles(projection, observations, *, sparse=True):
    """First entry is always full. Never impute a source register from a query."""
    answer = [profile(projection, observations)]
    if sparse:
        grid = fd.group(observations)
        for a in grid.complete:
            note = fd.ds.ANCHORS[a]
            layer = single_layer(observations, note)
            answer.append(profile(projection, layer, name=f"single-{note}"))
    return answer


def crossfit(projection, rows):
    require_train(rows)
    sources = {}
    observations = {}
    for singer in TRAIN:
        data = [r for r in rows if r.singer == singer]
        parts = folded({r.song for r in data})
        obs = [w for r in data for w in fd.measurements(r)]
        observations[singer] = obs
        for fold in range(FOLDS):
            candidates = profiles(projection, [w for w in obs if parts[w.song] != fold])
            for key, f in parts.items():
                if f == fold:
                    if any(key in p.songs or p.singer != singer for p in candidates):
                        raise ValueError("Reference bank includes the query song")
                    sources[singer, key] = candidates
    return sources, observations


def templates(rows):
    """Average over singers present for each phone. Training songs only."""
    require_train(rows)
    sums = np.zeros((len(TRAIN), seq.COUNT, ja.am.OUT))
    counts = np.zeros((len(TRAIN), seq.COUNT), dtype=int)
    for row in rows:
        i = TRAIN.index(row.singer)
        state = row.sequence.state
        y = ja.target(row.frames)
        for s in np.unique(state):
            use = state == s
            sums[i, s] += y[use].sum(axis=0, dtype=float)
            counts[i, s] += use.sum()
    available = (counts > 0).sum(0)
    if not available[seq.REST] or not available[seq.FIRST:seq.STOP].all():
        raise ValueError("No complete training vocabulary")
    mean = sums/np.maximum(counts[..., None], 1)
    table = mean.sum(0)/np.maximum(available[:, None], 1)
    # Use the consonant average if the training speakers never sang a symbol.
    consonants = (np.arange(seq.COUNT) > seq.STOP) & (available > 0)
    table[available == 0] = table[consonants].mean(0)
    return ja.table_check(table), counts


def prepare(root, path):
    projection, proof = field_from(path, root)
    targets = [r for name in TRAIN for r in cache.read(root/name, name, "train")]
    supports, observations = crossfit(projection, targets)
    train = [example(r) for r in targets]
    table, counts = templates(train)
    valid = [example(r) for name in TRAIN for r in cache.read(root/name, name, "valid")]
    full = {s:profile(projection, observations[s]) for s in TRAIN}
    if any(r.song in full[r.singer].songs for r in valid):
        raise ValueError("Validation song enters the profile")
    return train, valid, supports, full, table, counts, proof
