"""No-fit external study of score-only pitch and landmarks. Noncommercial local use.

The 109 Kodoku renditions are nested within 22 singers. Include meter
failures in coverage. Never align the score to the audio or correct octaves
prior to scoring. Lab timestamps are annotations, sometimes on the beat.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import fit_attacks as attack, kodoku_data as kd
from experiments import performance_data as pd, prepare_pitch as prep, tune_pitch
from utvocal import analysis_v2 as ac, articulation as art, score, tuning
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256


FORMAT = "utvocal.kodoku.score_study.v1"
BOOTSTRAP = 10000
SEED = 43497
CLASSES = (set("aiueo"), set("r ry n ny m N y w".split()),
           set("g b d z j".split()), set("k ky s sh p py t ty ts ch f h cl".split()))


def grid(events):
    return np.array([(e.start, e.end, e.midi) for e in events], dtype=np.int64)


def category(e):
    return next((i for i, c in enumerate(CLASSES) if e.sequence[0] in c), 4)


def item(e):
    """Map only unambiguous plain vowel and CV notes, from written symbols."""
    if len(e.sequence) not in (1, 2) or e.sequence[-1] not in art.NUCLEI:
        return None
    head = "" if len(e.sequence) == 1 else e.sequence[0]
    if head not in art.INITIALS:
        return None
    return art.Mora(e.start, e.end, e.midi, head, e.sequence[-1])


def timing(row, ref, context):
    pairs = [(m, e) for e in row.events if (m := item(e)) is not None]
    items = tuple(m for m, _ in pairs)
    forecasts = attack.estimates(items, ref, context)
    actual = np.array([(e.onset, e.nucleus[1]) for _, e in pairs])
    case = attack.Attacks(row.key, items, actual, 0)
    deviation = case.residual_ms()[:, 1]
    # Some releases snap the vowel label to the score tick. Count these,
    # rather than claiming that all targets are independent measurements.
    snapped = int((abs(deviation) <= .1).sum())
    results = {}
    for tag, prediction in forecasts.items():
        diff = (prediction-actual)/art.SAMPLES_PER_MS
        centered = diff-np.median(diff, axis=0)
        results[tag] = dict(**attack.measure(case, prediction), centered_ms=float(abs(centered).mean()))
    return dict(notes=len(items), consonants=sum(bool(v.initial) for v in items),
                on_grid=snapped, majority=snapped*2 >= len(items),
                vowel_bias_ms=float(np.median(deviation)), systems=results)


def pitch(row, tuner):
    notes = grid(row.events)
    categories = np.array([category(e) for e in row.events])
    # Length comes from the UST alone. Leave room for two neighboring
    # 5 ms prediction frames even if the last detector is at a note end.
    case = tune_pitch.song(row.key, notes, row.f0, row.score_samples+HOP, categories)
    curves = dict(flat=score.pitch_plan(case.units, case.samples, 0, flat=True),
                  smooth=case.a, rule=score.pitch_plan(case.units, case.samples, 0),
                  learned=tuner.predict(case.units, case.samples, 0))
    covered = prep.coverage(notes, row.f0)
    t = (case.rows+1)*HOP
    idx, inside = prep.coordinates(notes, t)
    if not inside.all() or covered["agreed"] != len(case.target):
        raise ValueError("Score window mismatch")
    plain = np.array([item(e) is not None for e in row.events])[idx]
    exact = (notes[idx, 2]-69)*100
    systems = {}
    for tag, curve in curves.items():
        err = case.measure(curve)-case.target
        metrics = {}
        for group, keep in (("all", np.ones(len(t), bool)), ("edge", case.edge),
                            ("center", ~case.edge), ("plain", plain)):
            if not keep.any():
                raise ValueError("No analyzable regions in this song")
            error = err[keep]
            metrics[group] = dict(**tune_pitch.metrics(error),
                                  centered=float(abs(error-np.median(error)).mean()))
        systems[tag] = metrics
    off = case.target-exact
    delta = abs(off)
    shift = (delta >= 1100) & (delta <= 1300)
    return dict(coverage=covered, octaves=int(shift.sum()), unknown=int((categories == 4).sum()),
                systems=systems)


def alignment(row):
    """Sanity checks on the supplied label clock, never fed back into forecasts."""
    t = np.arange(len(row.frames))*HOP+HOP//2
    inner = np.zeros(len(t), bool)
    active = np.zeros(len(t), bool)
    out = 0
    for e in row.events:
        for a, b in e.bounds:
            j, k = t.searchsorted((a, b))
            active[j:k] = True
        if e.nucleus:
            _, a, b = e.nucleus
            j, k = t.searchsorted((a+4*HOP, b-4*HOP))
            inner[j:k] = True
            out += int(b > (len(t)+1)*HOP)
    gap = ~active
    # Compare vowel interiors with pause frames at least 40 ms from any phone.
    pause = np.convolve(gap.astype(int), np.ones(17, dtype=int), mode="same") == 17
    level = row.frames[:, ac.LEVEL]*100/np.log(10)
    x, y = level[inner], level[pause]
    return dict(vowel_frames=len(x), pause_frames=len(y), outside=out,
                vowel_db=float(np.median(x)), pause_db=float(np.median(y)) if len(y) else None,
                voiced=float(row.frames[inner, ac.ACTIVE].mean()),
                tail=(row.events[-1].bounds[-1][1]-len(t)*HOP)/SR)


def cluster(values):
    """Paired resampling of singers. First give every song in a singer equal weight."""
    groups = defaultdict(list)
    for singer, value in values:
        groups[singer].append(value)
    means = np.array([np.mean(groups[k], axis=0) for k in sorted(groups)])
    if not len(means) or not np.isfinite(means).all():
        raise ValueError("Need nonempty finite cluster values")
    return means


def compare(rows, get, left, right):
    pairs = []
    for row in rows:
        x, y = get(row, left), get(row, right)
        if (x is None) != (y is None):
            raise ValueError("Paired conditions need the same targets")
        # Consonant duration is undefined for all-vowel performances.
        if x is not None:
            pairs.append((row["singer"], [x, y]))
    if not pairs:
        return None
    values = cluster(pairs)
    delta = values[:, 0]-values[:, 1]
    rng = np.random.default_rng(SEED)
    stat = rng.choice(delta, size=(BOOTSTRAP, len(delta))).mean(axis=1)
    return dict(left=left, right=right, songs=len(pairs), means=values.mean(axis=0).tolist(),
                delta=float(delta.mean()), lower=int((delta < 0).sum()), singers=len(delta),
                interval=np.quantile(stat, [.025, .975]).tolist())


def summarize(rows):
    if not rows:
        return None
    result = dict(songs=len(rows), singers=len({r["singer"] for r in rows}),
                  notes=sum(r["notes"] for r in rows), timed=sum(r["timing"]["notes"] for r in rows),
                  snapped=sum(r["timing"]["on_grid"] for r in rows),
                  consonants=sum(r["timing"]["consonants"] for r in rows),
                  unknown=sum(r["pitch"]["unknown"] for r in rows),
                  octaves=sum(r["pitch"]["octaves"] for r in rows))
    systems = rows[0]["pitch"]["systems"]
    result["coverage"] = {k:sum(r["pitch"]["coverage"][k] for r in rows)
                          for k in ("windows", "notated", "tracked", "agreed", "rest_voiced", "over_octave")}
    result["pitch"] = {}
    for group in systems["learned"]:
        result["pitch"][group] = {}
        for metric in ("mean_abs", "centered"):
            def get(r, tag):
                return r["pitch"]["systems"][tag][group][metric]
            result["pitch"][group][metric] = {k:compare(rows, get, "learned", k)
                                              for k in systems if k != "learned"}
        result["pitch"][group]["totals"] = {
            k:{f:sum(r["pitch"]["systems"][k][group][f] for r in rows)
               for f in ("frames", "within50", "over200")} for k in systems}
    result["timing"] = {}
    for metric in ("mean_ms", "centered_ms", "onset_ms", "vowel_ms", "duration_ms"):
        def get(r, tag):
            return r["timing"]["systems"][tag][metric]
        result["timing"][metric] = {k:compare(rows, get, "context", k)
                                    for k in ("beat", "aligned", "typical")}
    return result


def run(a):
    context = art.Timing.load(a.timing)
    ref = json.loads(a.timing.read_text(encoding="utf8"))["provenance"]
    tuner = tuning.Tuner.load(a.tuner)
    if (ref["panel"] != sha256(a.scores/"index.json") or ref["splits"] != pd.split()
            or tuner.provenance["splits"] != pd.split()
            or tuner.provenance["features"] != sha256(Path(tuning.__file__))):
        raise ValueError("Wrong model or study inputs")
    training = {s.key:prep.notes(s.phones) for s in pd.read(a.scores, "train")}
    grids, cases = {}, []
    for s in kd.read(a.data):
        grids[s.key] = grid(s.events)
        cases.append(dict(key=s.key, singer=s.singer, melody=s.melody, notes=len(s.events),
                          alignment=alignment(s), timing=timing(s, ref["medians"], context),
                          pitch=pitch(s, tuner)))
    pairs = [pair for pair in prep.overlap({**training, **grids})
             if (pair["first"] in training) != (pair["second"] in training)]
    matched = {pair[k] for pair in pairs for k in ("first", "second") if pair[k] in grids}
    partitions = dict(all=cases, no_eight=[c for c in cases if c["key"] not in matched],
                      shared_eight=[c for c in cases if c["key"] in matched],
                      few_snapped=[c for c in cases if not c["timing"]["majority"]],
                      majority_snapped=[c for c in cases if c["timing"]["majority"]])
    inputs = dict(data=a.data/"index.json", scores=a.scores/"index.json", timing=a.timing, tuner=a.tuner,
                  study=Path(__file__), **{module.__name__:Path(module.__file__) for module in
                  (attack, tune_pitch, prep, art, tuning, pd, score, kd)})
    return dict(format=FORMAT, credit=kd.CREDIT, inputs={k:sha256(p) for k, p in inputs.items()},
                bootstrap=BOOTSTRAP, seed=SEED, matches=pairs, cases=cases,
                summary={k:summarize(r) for k, r in partitions.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scores", "timing", "tuner", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.scores, args.data)):
        p.error("Use a new report outside the evaluation inputs")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for tag, row in result["summary"].items():
        if row:
            print(tag, row["singers"], row["songs"], row["notes"], row["coverage"]["agreed"])
            print(row["pitch"]["all"]["mean_abs"]["rule"])
            print(row["timing"]["mean_ms"]["aligned"])
