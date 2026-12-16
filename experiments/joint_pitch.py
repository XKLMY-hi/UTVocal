"""Fit score-only transition curves on NIT and PJS, then score a frozen choice.

No reference bank is required for neutral inference. The two proposed style
endpoints can optionally use the performer identity *if known*, or be mixed
by measuring one or more other songs. Neither uses the query recording.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import aligned_cache as cache, joint_scores as scores, tune_pitch as tp
from utvocal import acoustic as am, score, tuning
from utvocal.dsp import HOP
from utvocal.joint import intonation as it, nit, pjs
from utvocal.provenance import sha256


CORPORA = ("nit", "pjs")
RATES = (.0003, .003, .03)
FORMAT = "utvocal.joint_pitch.study.v1"


def inputs(args, split):
    result, skipped = {}, []
    for singer in CORPORA:
        source, _ = getattr(scores, singer+"_inputs")(getattr(args, singer), split)
        data = {}
        for row in cache.read(args.data/singer, singer, split):
            if row.clock != "written":
                raise ValueError("Only independent score clocks are allowed")
            if row.key not in source:
                if singer != "pjs":
                    raise ValueError("Missing written score")
                skipped.append(row.key)
                continue
            units = am.units(source[row.key])
            grid = [(u.note.start, u.note.end, u.note.midi) for u in units]
            if grid != [(n.start, n.stop, n.midi) for n in row.notes if n.midi is not None]:
                raise ValueError("Pitch, duration or absolute origin mismatch")
            cat = np.array([tuning.onset_class(u.note.lyric) for u in units])
            # Derive duration from notes, with room for the neighboring 5 ms frame.
            length = grid[-1][1]+HOP
            song = tp.song(row.key, np.asarray(grid), row.f0, length, cat)
            data[row.key] = song
        if data.keys() != source.keys():
            raise ValueError("Incomplete score partition")
        result[singer] = list(data.values())
    return result, skipped


def metadata(groups):
    return {k:dict(keys=[s.name for s in group], notes=sum(len(s.units) for s in group),
                   observed=sum(len(s.rows) for s in group), on_note=sum(s.windows for s in group))
            for k, group in groups.items()}


def signature(a):
    return dict(format=FORMAT, credits=[nit.CREDIT, pjs.CREDIT], baseline=sha256(a.tuner),
                training={k:sha256(a.data/k/"index.json") for k in CORPORA},
                nit=sha256(a.nit/"index.json"), pjs=sha256(pjs.verified(a.pjs)[0]),
                source={m.__name__:sha256(Path(m.__file__)) for m in
                        (cache, scores, scores.fit_attacks, tp, am, score, tuning, it)},
                script=sha256(Path(__file__)), rates=list(RATES))


@dataclass(frozen=True)
class Examples:
    x: torch.Tensor
    y: torch.Tensor
    q: torch.Tensor

    @classmethod
    def build(cls, songs, *, prior=False):
        x = np.concatenate([s.measure(s.features if prior else it.design(s.units, s.samples, 0)) for s in songs])
        y = np.concatenate([(s.target-s.measure(s.a))/100. for s in songs])
        q = np.concatenate([np.full(len(s.rows), 1./(len(s.rows)*len(songs)), np.float32) for s in songs])
        return cls(*(torch.from_numpy(v).float() for v in (x, y, q)))

    def equations(self, weights):
        # Accumulate small blocks in float64. Weight each song equally on each iteration.
        p = len(weights)
        xx = torch.zeros((p, p), dtype=torch.float64)
        xy = torch.zeros(p, dtype=torch.float64)
        for x, y, q in zip(self.x.split(8192), self.y.split(8192), self.q.split(8192), strict=True):
            w = q*.35/(x@weights-y).abs().clamp_min(.35)
            xw = x.T*w
            xx += xw@x
            xy += xw@y
        return xx, xy


def solve(data, reg, iterations=10):
    """Solve a Huber ridge model, averaging songs within singer before pooling."""
    cols = data[0].x.shape[1]
    if reg <= 0 or iterations < 1 or any(g.x.shape[1] != cols or g.y.shape != g.q.shape
                                        or len(g.x) != len(g.y) for g in data):
        raise ValueError("Invalid robust regression inputs")
    w = torch.zeros(cols)
    eye = torch.eye(cols, dtype=torch.float64)*reg*len(data)
    eye[0, 0] = reg*.05*len(data)
    for _ in range(iterations):
        xx, xy = zip(*(g.equations(w) for g in data), strict=True)
        w = torch.linalg.solve(sum(xx)+eye, sum(xy)).float()
    if not torch.isfinite(w).all():
        raise ValueError("Invalid intonation weights")
    return w.numpy()


def tendencies(model, song):
    return (song.target, *(song.measure(model.predict(song.units, song.samples, 0, style=t)) for t in (0., 1.)))


def predict(m, s, amount=.5):
    if m == "smooth":
        return s.a
    if m == "rule":
        return score.pitch_plan(s.units, s.samples, 0)
    if isinstance(m, it.Model):
        return m.predict(s.units, s.samples, 0, style=amount)
    return m.predict(s.units, s.samples, 0)


def assess(s, curve):
    err = s.measure(curve)-s.target
    regions = dict(all=np.ones(len(err), bool), edge=s.edge, inside=~s.edge)
    result = {}
    for key, flag in regions.items():
        if not flag.any():
            raise ValueError("Missing stable or transition estimates")
        result[key] = tp.metrics(err[flag])
    steps = np.diff(curve)[s.active[:-1] & s.active[1:]]
    result["motion"] = dict(steps=len(steps), jumps=int((abs(steps) > 100).sum()),
                            p99=float(np.percentile(abs(steps), 99)), maximum=float(np.max(abs(steps))))
    return result


def aggregate(values):
    result = {}
    for k in ("all", "inside", "edge"):
        rows = [x[k] for x in values]
        result[k] = {name:sum(x[name] for x in rows) for name in ("frames", "within50", "over200")}
        result[k].update({name:float(np.mean([x[name] for x in rows])) for name in ("mean_abs", "bias", "p95")})
    result["motion"] = dict(maximum=max(x["motion"]["maximum"] for x in values),
                            jumps=sum(x["motion"]["jumps"] for x in values),
                            steps=sum(x["motion"]["steps"] for x in values))
    return result


def check_model(data, m, amount=.5):
    result = {}
    for i, (k, v) in enumerate(data.items()):
        value = amount[i] if isinstance(amount, (tuple, list)) else amount
        result[k] = aggregate([assess(s, predict(m, s, value)) for s in v])
    return result


def balanced(summary):
    return float(np.mean([r["all"]["mean_abs"] for r in summary.values()]))


def calibrations(train, m):
    rows = {}
    for k in CORPORA:
        cases = sorted(train[k], key=lambda x:x.name)
        parts = [tendencies(m, s) for s in cases[:5]]
        rows[k] = dict(first=it.infer(parts[:1]), five=it.infer(parts))
    return rows


def training(a):
    t0 = time.perf_counter()
    sign = signature(a)
    train, left = inputs(a, "train")
    valid, skipped = inputs(a, "valid")
    train_info = metadata(train)
    print("input", [(k, x["notes"], x["observed"]) for k, x in train_info.items()], "omitted", left, skipped,
          round(time.perf_counter()-t0, 1), flush=True)
    overview = {"baseline":check_model(valid, tuning.Tuner.load(a.tuner)), "smooth":check_model(valid, "smooth")}
    prior = [Examples.build(group, prior=True) for group in train.values()]
    weights = solve(prior, .0003)
    ridge = tuning.Tuner(((weights[:, None], np.zeros(1, np.float32)),), dict(recipe=sign))
    overview["pooled86"] = check_model(valid, ridge)
    del prior
    sets = [Examples.build(group) for group in train.values()]
    candidates = []
    for reg in RATES:
        shared = solve(sets, reg)
        split = np.stack([solve([g], reg) for g in sets])
        proof = dict(recipe=sign, training=train_info, regularization=reg)
        average = it.Model(np.stack([shared]*2), dict(proof, mode="pooled"))
        model = it.Model(split, dict(proof, mode="two"))
        pooled = check_model(valid, average)
        mean = check_model(valid, model)
        known = check_model(valid, model, [0., 1.])
        # Select neutral and style models separately on validation songs only.
        # For the two-endpoint model weight known and neutral usage equally.
        objective = .5*(balanced(mean)+balanced(known))
        print(reg, "valid pooled/neutral/known", *[round(balanced(x), 4) for x in (pooled, mean, known)],
              round(time.perf_counter()-t0, 1), flush=True)
        candidates.append((average, model, dict(reg=reg, pooled=pooled, neutral=mean,
                                               known=known, objective=objective)))
    pooled, _, _ = min(candidates, key=lambda x:balanced(x[-1]["pooled"]))
    _, chosen, _ = min(candidates, key=lambda x:x[-1]["objective"])
    styles = calibrations(train, chosen)
    for label in ("first", "five"):
        overview[label] = check_model(valid, chosen, [styles[k][label] for k in CORPORA])
    if signature(a) != sign:
        raise ValueError("Experiment inputs changed while fitting")
    a.out.mkdir(exist_ok=False, parents=True)
    files = {}
    for name, m in (("pooled", pooled), ("style", chosen), ("pooled86", ridge)):
        fn = a.out/(name+".json")
        m.save(fn)
        files[name] = sha256(fn)
        disk = type(m).load(fn)
        for group in valid.values():
            np.testing.assert_array_equal(predict(m, group[0]), predict(disk, group[0]))
    result = dict(proof=sign, weights=files, validation=metadata(valid), omitted=dict(train=left, valid=skipped),
                  references=styles, overview=overview, candidates=[row[-1] for row in candidates],
                  elapsed=time.perf_counter()-t0)
    with (a.out/"validation.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("selected", pooled.proof["regularization"], chosen.proof["regularization"], styles)


def verified(a):
    sign = signature(a)
    doc = json.loads((a.frozen/"validation.json").read_text(encoding="utf8"))
    if doc["proof"] != sign:
        raise ValueError("Inputs differ from the chosen model")
    models = {}
    for name in ("pooled", "style", "pooled86"):
        file = a.frozen/(name+".json")
        if sha256(file) != doc["weights"][name]:
            raise ValueError("Pitch weights changed")
        models[name] = tuning.Tuner.load(file) if name == "pooled86" else it.Model.load(file)
    rate = min(doc["candidates"], key=lambda x:x["objective"])["reg"]
    if (models["style"].proof["regularization"] != rate or models["style"].proof["recipe"] != sign
            or models["pooled"].proof["recipe"] != sign or models["pooled86"].provenance["recipe"] != sign):
        raise ValueError("Incorrect voice or recipe")
    return models, doc


def frozen(a):
    models, doc = verified(a)
    models.update(baseline=tuning.Tuner.load(a.tuner), smooth="smooth", rule="rule")
    data, skipped = inputs(a, "test")
    results = {}
    for i, (k, rows) in enumerate(data.items()):
        songs = []
        for s in rows:
            systems = {name:assess(s, predict(m, s)) for name, m in models.items()}
            for label, amount in dict(known=float(i), **doc["references"][k]).items():
                systems[label] = assess(s, predict(models["style"], s, amount))
            songs.append(dict(key=s.name, systems=systems))
        stats = {name:aggregate([r["systems"][name] for r in songs]) for name in songs[0]["systems"]}
        results[k] = dict(summary=stats, songs=songs)
        print(k, {name:round(r["all"]["mean_abs"], 3) for name, r in stats.items()})
    report = dict(validation=sha256(a.frozen/"validation.json"), test=metadata(data), omitted=skipped,
                  results=results)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


def common(p):
    for name in ("data", "nit", "pjs", "tuner", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--frozen", type=Path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    a = parser.parse_args()
    if (a.out.exists() or a.frozen and a.out.suffix.lower() != ".json"
            or any(a.out.resolve().is_relative_to(p.resolve()) for p in (a.nit, a.pjs, a.data))):
        parser.error("Supply a new training directory or fresh test report outside the data")
    torch.set_num_threads(2)
    if a.frozen is None:
        training(a)
    else:
        frozen(a)
