"""Evaluate a frozen Japanese acoustic model in connected singing.

Local, noncommercial Kodoku research only. No fitting or individual profiles,
spectra or audio in the output. Pair reference and query performances by
singer, then swap the reference while matching its nominal source register.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import evaluate_joint as ej, joint_panel as jp, joint_scores as sc
from experiments import kodoku_refs as kd, refine_score as rs
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.joint import anchor, recenter, sequence as seq, tract as tr
from utvocal.joint.recordings import Phone
from utvocal.provenance import sha256


def clock(events, frames):
    """Real performance landmarks. Use only for scoring or in the aligned arm."""
    stop = frames*HOP
    phones, midi = [], []

    def push(end, label, note):
        start = phones[-1].stop if phones else 0
        if end < start:
            raise ValueError("Overlapping evaluation phones")
        if end > start:
            phones.append(Phone(label, start, end))
            midi.append(note)

    for e in events:
        for label, (a, b) in zip(e.sequence, e.bounds, strict=True):
            push(min(a, stop), "_", seq.PAD)
            push(min(b, stop), label, e.midi)
    push(stop, "_", seq.PAD)
    return tuple(phones), seq.encode(phones, midi, frames)


def written(events, timing, tuner):
    """Use UST symbols, times and pitches only. Omit unsupported events explicitly."""
    items = tuple(x for e in events if (x := kd.general.item(e)) is not None)
    plan, script, _, _ = sc.design(items, timing, tuner)
    return script, plan.lead, len(events)-len(items)


@dataclass(frozen=True)
class Query:
    row: object
    phones: tuple
    truth: seq.Sequence
    score: seq.Sequence
    lead: int
    omitted: int

    @property
    def frames(self):
        return self.row.frames

    @classmethod
    def make(cls, row, timing, tuner):
        script, lead, missed = written(row.events, timing, tuner)
        return cls(row, *clock(row.events, len(row.frames)), script, lead, missed)


@dataclass(frozen=True)
class Support:
    singer: str
    fold: int
    register: int
    references: tuple
    targets: tuple
    sparse: tuple
    dense: tuple

    def check(self):
        if (not self.references or not self.targets or set(self.references) & set(self.targets)
                or len(set(self.references+self.targets)) != len(self.references)+len(self.targets)
                or any(k.split("__")[0] != self.singer for k in self.references+self.targets)
                or any(o.song not in self.references for o in self.dense)
                or tuple(r.vowel for r in self.sparse) != tuple(tr.VOWELS)
                or not {r.source for r in self.sparse} <= {x.ref.source for x in self.dense}
                or any(abs(r.midi-self.register) > 1.5 for r in self.sparse)):
            raise ValueError("Invalid held singer support")

    def full(self, field):
        """One equally weighted measurement per occupied vowel and register."""
        cells = defaultdict(list)
        for r in self.dense:
            cells[r.register, tr.VOWELS.index(r.ref.vowel)].append(r.ref)
        pitch, vowel, shape = [], [], []
        for (_, v), refs in sorted(cells.items()):
            pitch.append(np.mean([r.midi for r in refs]))
            vowel.append(v)
            shape.append(np.mean([r.envelope for r in refs], axis=0))
        return field.solve(field.collect(pitch, vowel, shape))


def groups(songs):
    candidates, excluded = [], []
    for s, f, a, b, src, available, _, _ in kd.panels(songs):
        if not available:
            excluded.append((s, f))
            continue
        register = min(available, key=lambda n:(abs(n-63), n))
        case = Support(s, f, register, tuple(a), tuple(b), kd.supports(src, register),
                       tuple(o for notes in src.values() for o in notes))
        case.check()
        candidates.append(case)
    return candidates, excluded


def rival(case, candidates):
    # Deterministic circular assignment. Never use proximity in target audio.
    pool = sorted([c for c in candidates if c.fold == case.fold and c.register == case.register],
                  key=lambda c:c.singer)
    p = next(i for i, c in enumerate(pool) if c.singer == case.singer)
    return pool[(p+1)%len(pool)] if len(pool) > 1 else None


def test_windows(songs):
    """Inner 60 percent of stable labeled vowels, including failed predictions."""
    records = {}
    for key, s in songs.items():
        windows = jp.windows(s)
        a, usable = jp.diag.features(s.frames, windows)
        if not usable.all():
            raise ValueError("Non-periodic template")
        v = [p for p, _, _ in windows]
        n = [s.truth.midi[(i+j)//2] for _, i, j in windows]
        records[key] = dict(windows=windows, y=a, v=v, n=n)
    ids = np.array([k for k, r in records.items() for _ in r["v"]])
    values = np.vstack([r["y"] for r in records.values()])
    v = np.concatenate([r["v"] for r in records.values()])
    n = np.concatenate([r["n"] for r in records.values()])
    for key, r in records.items():
        # If another queried song lacks a whole vowel, still score acoustic
        # error on every window. Never borrow the missing row from support.
        selected = ids == key
        if len(np.unique(v[~selected])) == tr.K:
            columns = []
            for letter in range(tr.K):
                choose = (~selected) & (v == letter)
                weight = np.exp(-.5*((n[selected, None]-n[choose][None])/2.)**2)+.003
                columns.append((weight@values[choose])/weight.sum(1, keepdims=True))
            r["templates"] = np.stack(columns, axis=1)
            r["real"] = jp.diag.retrieve(r["y"], np.ones(len(r["y"]), bool), r["templates"])
    return records


def measured(song, table, controls):
    y, valid = jp.diag.features(controls, table["windows"])
    empty = np.array([], dtype=int)
    z = jp.diag.compare_labels(empty, empty, empty)
    if "templates" in table:
        pred = jp.diag.retrieve(y, valid, table["templates"])
        z = jp.diag.compare_labels(np.asarray(table["v"]), table["real"], pred)
    err = abs(y-table["y"]).mean(-1)*tr.DB
    low = np.asarray(table["n"]) < 60
    scores = jp.jo.measure(song.frames, controls, song.truth.state)
    # Compare the short-time spectral trajectory to the actual movement
    # inside the labeled stable vowel interval, not just average color.
    def movement(x):
        env = tr.zero_gain(x[:, ac.ENV])
        return np.asarray([np.mean(abs(env[a+2:b]-env[a:b-2]))*tr.DB for _, a, b in table["windows"]])

    target = movement(song.frames)
    actual = movement(controls)
    stats = dict(**scores, window_db=float(err.mean()), motion=float(actual.mean()),
                 target_motion=float(target.mean()), motion_error=float(abs(target-actual).mean()))
    if z["total"]:
        stats.update(hit=z["correct"]/z["total"], real_rate=z["recorded"]/z["total"])
    detail = dict(labels=z, lower=int(low.sum()), scores=stats)
    return detail, err


def variants(priors, script, bank, bias):
    for name, model in priors.items():
        pred = model.predict(script, bank)
        yield name, pred
        if name == "aux":
            for tag, rate in (("soft", .5), ("center", 1.)):
                yield tag, anchor.blend(pred, script, bank, rate)
            yield "offset", bias.apply(pred, script)
            for tag, amount in (("mean50", .5), ("mean75", .75), ("mean100", 1.)):
                yield tag, recenter.adjust(pred, script, bank, amount)


def case_report(data, case, other, timing, tuner, models):
    case.check()
    base = models["aux"]
    p = base.projection
    banks = {"single":p.bank(p.field.prepare(case.sparse)), "full":p.bank(case.full(p.field))}
    if other is not None:
        if (case.singer == other.singer or case.fold != other.fold or case.register != other.register
                or set(case.targets) & set(other.references)):
            raise ValueError("Bad paired bank")
        banks["swap"] = p.bank(p.field.prepare(other.sparse))
    offsets = {k:anchor.Bias.estimate(base, bank) for k, bank in banks.items()}
    songs = {k:Query.make(data[k], timing, tuner) for k in case.targets}
    tables = test_windows(songs)
    report = []
    for key, song in songs.items():
        scores, losses = {}, {}
        for timing_id, script, lead in (("aligned", song.truth, 0), ("score", song.score, song.lead)):
            for label, bank in banks.items():
                for system, x in variants(models, script, bank, offsets[label]):
                    if system == "bare" and label != "single":
                        continue
                    output = sc.match(x, lead, len(song.frames))
                    result, err = measured(song, tables[key], output)
                    tag = timing_id+"/"+system
                    if label == "single":
                        losses[tag] = err
                    if label == "swap":
                        gap = err-losses[tag]
                        scores[tag+"/single"]["scores"].update(
                            swap_db=float(gap.mean()), swap_win=float(.5+.5*np.sign(gap).mean()))
                    else:
                        scores[tag+"/"+label] = result
        report.append(dict(singer=case.singer, key=key, fold=case.fold, register=case.register,
                           rival=other.singer if other else None, notes=len(song.row.events), omitted=song.omitted,
                           windows=len(tables[key]["v"]), results=scores))
    return report


def summarize(rows):
    result = {}
    if not rows:
        raise ValueError("No independent songs")
    for tag in rows[0]["results"]:
        all_rows = [r["results"][tag] for r in rows]
        keys = sorted(set().union(*(x["scores"] for x in all_rows)))
        stats = {}
        for key in keys:
            values = kd.general.cluster((r["singer"], v["scores"][key])
                                        for r, v in zip(rows, all_rows, strict=True) if key in v["scores"])
            stats[key] = float(values.mean())
        labels = dict(matrix=np.sum([x["labels"]["matrix"] for x in all_rows], axis=0).tolist())
        for k in ("recorded", "correct", "total", "rejected"):
            labels[k] = sum(x["labels"][k] for x in all_rows)
        result[tag] = dict(means=stats, labels=labels)
    return result


def run(args):
    start = time.perf_counter()
    paths = dict(bare=args.bare, fixed=args.fixed, guided=args.parent)
    models, weights = {}, {}
    for name, path in paths.items():
        models[name], info = ej.verified(path, args.data, args.field, args.device)
        weights[name] = info["sha256"]
        if models[name].model.mode != name:
            raise ValueError("Unexpected model role")
    models["aux"], info = rs.verified(args.model, args)
    weights["aux"] = info["sha256"]
    proof = dict(panel=sha256(args.held/"index.json"), weights=weights, recipe=info["proof"],
                 script=sha256(Path(__file__)), anchor=sha256(Path(anchor.__file__)),
                 helpers={m.__name__:sha256(Path(m.__file__)) for m in (kd, kd.general, jp, jp.diag, recenter)})
    timing, tuner = rs.data.Timing.load(args.timing), rs.data.Tuner.load(args.tuner)
    data = {r.key:r for r in kd.kd.read(args.held)}
    counts = Counter()
    catalog = {k:kd.observe(row, counts) for k, row in data.items()}
    panels, excluded = groups(catalog)
    reports = []
    for i, case in enumerate(panels):
        other = rival(case, panels)
        reports += case_report(data, case, other, timing, tuner, models)
        print(i+1, "/", len(panels), len(reports), round(time.perf_counter()-start, 2), flush=True)
    paired = [r for r in reports if r["rival"] is not None]
    return dict(proof=proof, credits=kd.kd.CREDIT, observations=counts, excluded=excluded,
                singers=len({r["singer"] for r in reports}), windows=sum(r["windows"] for r in reports),
                paired_singers=len({r["singer"] for r in paired}), paired_songs=len(paired),
                songs=len(reports), notes=sum(r["notes"] for r in reports),
                omitted=sum(r["omitted"] for r in reports), summary=summarize(reports), cases=reports,
                elapsed_s=time.perf_counter()-start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    rs.common(ap)
    for name in ("model", "held", "bare", "fixed"):
        ap.add_argument("--"+name, type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve())
                                for p in (args.data, args.nit, args.pjs, args.held)):
        ap.error("Keep numerical reports outside the original data")
    torch.set_num_threads(1)
    report = run(args)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("held singers", report["singers"], report["songs"], "queries")
