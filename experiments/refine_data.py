"""Generate score-only conditioning for a second acoustic training stage."""

from dataclasses import dataclass, replace

import numpy as np

from experiments import aligned_cache as cache, joint_examples as ex, joint_objective as jo
from experiments import joint_scores as sc, voicing_evidence as voice
from utvocal.articulation import Timing
from utvocal.dsp import HOP
from utvocal.joint import sequence as seq
from utvocal.tuning import Tuner


def crop(clock, lead, length):
    """Crop to the same grid as loss targets. Pad outside the score with silence."""
    if lead < 0 or lead%HOP or length <= 0:
        raise ValueError("Use integral pre-roll and positive frames")

    def on_axis(x, value):
        part = x[lead//HOP:lead//HOP+length]
        pad = ((0, length-len(part)),)+((0, 0),)*(part.ndim-1)
        return np.pad(part, pad, constant_values=value)

    return seq.Sequence(on_axis(clock.tokens, seq.REST), on_axis(clock.features, 0.), on_axis(clock.midi, seq.PAD))


@dataclass(frozen=True)
class Song:
    target: object
    items: tuple
    clock: seq.Sequence
    truth: seq.Sequence
    lead: int

    def proposed(self):
        r = self.target
        return ex.Example(r.singer, r.song, r.key, r.split, crop(self.clock, self.lead, len(r.frames)), r.frames)


def scores(args, split):
    timing, tuner = Timing.load(args.timing), Tuner.load(args.tuner)
    data, coverage = [], {}
    for singer in ex.TRAIN:
        labels, coverage[singer] = (sc.nit_inputs(args.nit, split) if singer == "nit"
                                    else sc.pjs_inputs(args.pjs, split))
        rows = list(cache.read(args.data/singer, singer, split))
        if {x.key for x in rows} != set(coverage[singer]):
            raise ValueError("Notated and recorded partitions disagree")
        for row in rows:
            if row.key not in labels:
                if coverage[singer][row.key].get("excluded") != "pitch_mismatch":
                    raise ValueError("Missing score")
                continue
            items = labels[row.key]
            # Only the written sequence, frozen timing model and tuner enter this call.
            plan, sequence, _, _ = sc.design(items, timing, tuner)
            data.append(Song(row, items, sequence, ex.example(row).sequence, plan.lead))
    return data, coverage


def banks(projection, root):
    dense, sparse = {}, {}
    for s in ex.TRAIN:
        obs = [w for row in cache.read(root/s, s, "train") for w in ex.fd.measurements(row)]
        dense[s] = ex.profile(projection, obs)
        sparse[s] = ex.profile(projection, ex.single_layer(obs, 63), name="single-63")
    return dict(single=sparse, full=dense)


def evaluate(prior, songs, profiles):
    per_singer, meters = {}, {}
    for song in songs:
        r = song.target
        bank = profiles[r.singer]
        if r.song in bank.songs or r.split not in ("valid", "test") or r.singer not in ex.TRAIN:
            raise ValueError("Reference and evaluation songs must be distinct")
        y = sc.match(prior.predict(song.clock, bank.bank), song.lead, len(r.frames))
        m = jo.measure(r.frames, y, song.truth.state)
        per_singer.setdefault(r.singer, {})[r.song] = m
        row = voice.compare(r, song.items, y, song.proposed().sequence)
        meters.setdefault(r.singer, []).append(row)
    summary = jo.aggregate(per_singer)
    return dict(mean=float(np.mean([d["score"] for d in summary.values()])), speakers=summary,
                voicing={s:voice.combine(rows) for s, rows in meters.items()})
