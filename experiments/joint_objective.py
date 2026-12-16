"""Balanced cross-song training crops and aligned evaluation metrics."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from experiments import joint_examples as ex
from utvocal import analysis_v2 as ac
from utvocal.joint import acoustics as ja, sequence as seq, tract as tr


class Batches:
    """Sample an artist, song, clip, reference and continuous crop in that order."""

    def __init__(self, rows, profiles, table, length, seed):
        ex.require_train(rows)
        if length < 32 or min(len(row.frames) for row in rows) < length:
            raise ValueError("Unsupported crop size")
        self.length = length
        self.seed = seed
        self.songs = {}
        self.support = {}
        self.table = ja.table_check(table)
        offset = 0
        tracks = defaultdict(lambda:defaultdict(list))
        weights = []
        unique = {}
        for row in rows:
            data = row.frames
            key = row.singer, row.song
            choices = profiles[key]
            if not choices or any(p.singer != row.singer or row.song in p.songs for p in choices):
                raise ValueError("Improper cross-song reference")
            self.support[key] = tuple(unique.setdefault(id(p), (len(unique), p))[0] for p in choices)
            tracks[row.singer][row.song].append((offset, len(data)))
            offset += len(data)
            active = row.sequence.on
            level = np.clip((data[:, ac.LEVEL]*tr.DB+57.)/30., 0., 1.)
            weight = active*(.15+.85*level)
            weight_shape = weight*(.10+.90*data[:, ac.STRENGTH])
            weights.append(np.column_stack((active, weight, weight_shape)).astype(np.float32))
        for singer, songs in tracks.items():
            self.songs[singer] = tuple((k, tuple(v)) for k, v in sorted(songs.items()))
        presets = [p.bank for _, p in sorted(unique.values())]
        self.vowels = np.stack([x.vowels for x in presets])
        self.delta = np.stack([x.delta for x in presets])
        self.global_shape = np.stack([x.global_shape for x in presets])
        self.tokens = np.concatenate([x.sequence.tokens for x in rows])
        self.features = np.concatenate([x.sequence.features for x in rows])
        self.midi = np.concatenate([x.sequence.midi for x in rows])
        self.targets = np.concatenate([ja.target(x.frames) for x in rows])
        self.weight = np.concatenate(weights)

    def indices(self, step, batch):
        if step < 1 or batch < 2:
            raise ValueError("Expected a positive step and multiple training windows")
        rng = np.random.default_rng([self.seed, step])
        starts, banks = [], []
        for j in range(batch):
            s = ex.TRAIN[(step+j)%len(ex.TRAIN)]
            songs = self.songs[s]
            song, clips = songs[rng.integers(len(songs))]
            start, n = clips[rng.integers(len(clips))]
            starts.append(start+rng.integers(n-self.length+1))
            choices = self.support[s, song]
            banks.append(choices[0] if len(choices) == 1 or rng.random() < .65
                         else choices[rng.integers(1, len(choices))])
        return np.asarray(starts)[:, None]+np.arange(self.length), np.asarray(banks)

    def take(self, step, batch, mode, device):
        ids, banks = self.indices(step, batch)
        tokens = self.tokens[ids]
        state = tokens[:, :, 1]
        midi = self.midi[ids]
        base = self.table[state]
        if mode == "bare":
            color = np.zeros((*state.shape, ja.COLOR), np.float32)
        elif mode in ja.MODES:
            v = state-seq.FIRST
            vowel = (v >= 0) & (v < tr.K)
            index = np.broadcast_to(banks[:, None], v.shape)[vowel], midi[vowel], v[vowel]
            base[..., ja.SHAPE][vowel] = self.vowels[index]
            color = np.broadcast_to(self.global_shape[banks, None, :], (*state.shape, ja.COLOR)).copy()
            color[state == seq.REST] = 0.
            color[vowel] = self.delta[index]
        else:
            raise ValueError("Unknown voice conditioning")
        y = (self.targets[ids]-base)/ja.SCALE
        arrays = (tokens, self.features[ids], midi, color, y, self.weight[ids])
        return tuple(torch.from_numpy(x).to(device) for x in arrays)


def objective(out, truth, weights):
    channels = F.smooth_l1_loss(out, truth, reduction="none", beta=.40)
    level, tone, shape, bands, flatness = channels.split((1, 1, tr.N, len(ac.EDGES)-1, 4), -1)
    energy, audible, voiced = weights.unbind(-1)

    def mean(x, w):
        return (x.mean(-1)*w).sum()/w.sum().clamp_min(1.)

    # Match trajectories inside active phones. Do not train on arbitrary
    # envelope jumps into silence where there is no stable reference.
    dynamic = F.smooth_l1_loss(out[:, 1:]-out[:, :-1], truth[:, 1:]-truth[:, :-1],
                               reduction="none", beta=.20)
    slope = mean(dynamic[..., ja.SHAPE], torch.minimum(voiced[:, 1:], voiced[:, :-1]))
    return (mean(level, energy)+mean(tone, energy)+1.8*mean(shape, voiced)
            +mean(bands, audible)+.25*mean(flatness, audible)+.2*slope)


def measure(truth, prediction, state):
    """Compute all masks from annotations and observed targets. Silence predictions still count."""
    if (truth.shape != prediction.shape or not np.isfinite(prediction).all()
            or state.shape != (len(truth),) or truth.shape[1] != ac.CHANNELS):
        raise ValueError("Unaligned or nonfinite acoustic estimates")
    on = state != seq.REST
    loud = (truth[:, ac.LEVEL] > np.log(.003)/5) & on
    voiced = (truth[:, ac.LEVEL] > np.log(.008)/5) & (truth[:, ac.STRENGTH] >= .80) & on
    v = (state >= seq.FIRST) & (state < seq.STOP) & voiced
    e = abs(np.maximum(prediction[:, ac.LEVEL]*tr.DB, -80.)-np.maximum(truth[:, ac.LEVEL]*tr.DB, -80.))
    shape = abs(tr.zero_gain(prediction[:, ac.ENV])-tr.zero_gain(truth[:, ac.ENV])).mean(-1)*tr.DB
    bands = abs(prediction[:, ac.BANDS]-truth[:, ac.BANDS]).mean(-1)*tr.DB
    t = abs(prediction[:, ac.STRENGTH]-truth[:, ac.STRENGTH])
    if not v.any() or not loud.any():
        raise ValueError("No audible voiced vowels in this song")

    def avg(x, use):
        return float(np.mean(x[use], dtype=np.float64))

    y = dict(level_db=avg(e, on), tone=avg(t, on), shape_db=avg(shape, voiced),
             bands_db=avg(bands, loud), vowel_db=avg(shape, v), voiced=int(voiced.sum()),
             vowels=int(v.sum()), phones=int(on.sum()), audible=int(loud.sum()))
    y["score"] = (y["level_db"]/8.+y["tone"]/.25+y["shape_db"]/6.+y["bands_db"]/8.)/4.
    return y


def aggregate(songs):
    result = {}
    for s, values in songs.items():
        result[s] = {}
        for k, v in next(iter(values.values())).items():
            a = [song[k] for song in values.values()]
            result[s][k] = sum(a) if type(v) is int else float(np.mean(a))
    return result


def evaluate(model, rows, profiles, *, learned=True):
    grouped = defaultdict(list)
    for r in rows:
        profile = profiles.get(r.singer)
        if profile is not None and profile.singer == r.singer and r.song in profile.songs:
            raise ValueError("Never use a query song to construct its own reference bank")
        bank = None if profile is None else profile.bank
        prediction = model.predict(r.sequence, bank, learned=learned)
        grouped[r.singer, r.song].append((r.frames, prediction, r.sequence.state))
    detail = defaultdict(dict)
    for (singer, song), parts in sorted(grouped.items()):
        detail[singer][song] = measure(*(np.concatenate(a) for a in zip(*parts, strict=True)))
    summary = aggregate(detail)
    return dict(score=float(np.mean([s["score"] for s in summary.values()])),
                by_singer=summary, detail=dict(detail))
