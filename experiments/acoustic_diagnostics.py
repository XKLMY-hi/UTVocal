"""Separate pitch-dependent vowel shape, voicing decisions and F0 tracking.

The second probe weights the training gallery by the written note. The
unweighted five-class probe remains in the report. No calibration on test audio.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import check_acoustic as chk, performance_data as songs, train_acoustic as train
from experiments.fit_attacks import attacks
from utvocal import acoustic as am, analysis_v2 as ac, code_texture, performance as perf
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.timbre import centered


VIEWS = ("plain", "register")
ARMS = ("typical", "frame", "temporal", "average", "blend", "guard", "sharp")


def positions(song):
    windows = chk.nuclei(song)
    if not windows:
        raise ValueError("No stable evaluation nuclei")
    centers = np.array([(i+j)*HOP/2 for _, i, j in windows])
    indices = np.searchsorted([p.stop for p in song.phones], centers, side="right")
    midis = []
    for (label, _, _), pos in zip(windows, indices, strict=True):
        p = song.phones[pos]
        if p.symbol != "aiueo"[label] or p.midi is None:
            raise ValueError("Wrong notated vowel")
        midis.append(p.midi)
    return windows, np.asarray(midis)


def features(frames, windows):
    curve, valid = [], []
    for _, i, j in windows:
        p = frames[i:j]
        curve.append(p[:, ac.ENV].mean(0))
        valid.append(p[:, ac.LEVEL].mean() >= np.log(.008)/5 and p[:, ac.STRENGTH].mean() >= .5)
    return centered(np.stack(curve)), np.asarray(valid)


class Gallery:
    def __init__(self, rows):
        midi, curves, labels = [], [], []
        for song in rows:
            windows, notes = positions(song)
            env, good = features(song.frames, windows)
            if not good.all():
                raise ValueError("Unvoiced training template")
            midi.extend(notes)
            curves.extend(env)
            labels.extend(k for k, _, _ in windows)
        self.midi = np.array(midi)
        self.labels = np.array(labels)
        self.curves = np.asarray(curves)
        self.sizes = np.bincount(self.labels, minlength=5)
        if min(self.sizes) == 0:
            raise ValueError("Missing training vowel")

    def templates(self, notes, view):
        if view not in VIEWS:
            raise ValueError("Unknown gallery method")
        kernels = []
        for k in range(5):
            select = self.labels == k
            diff = np.asarray(notes)[:, None]-self.midi[select][None, :]
            weights = np.ones_like(diff, float)
            if view == "register":
                weights = np.exp(-.5*(diff/2.)**2)+.003
            kernels.append((weights @ self.curves[select])/weights.sum(-1, keepdims=True))
        return np.stack(kernels, axis=1)


def retrieve(envelopes, valid, templates):
    dist = abs(envelopes[:, None]-templates).mean(-1)
    unique = (dist == dist.min(1, keepdims=True)).sum(1) == 1
    return np.where(valid & unique, dist.argmin(1), 5)


def compare_labels(labels, truth, generated):
    if labels.shape != truth.shape or labels.shape != generated.shape:
        raise ValueError("Expected complete paired vowel observations")
    right = truth == labels
    hit = generated == labels
    matrix = np.zeros((5, 6), dtype=int)
    np.add.at(matrix, (labels, generated), 1)
    return dict(total=len(hit), recorded=int(right.sum()), correct=int(hit.sum()),
                lost=int((right & ~hit).sum()), fixed=int((~right & hit).sum()),
                same=int((truth == generated).sum()), rejected=int((generated == 5).sum()),
                matrix=matrix.tolist())


def classify(song, p, gallery):
    windows, notes = positions(song)
    labels = np.asarray([k for k, _, _ in windows])
    true, ok = features(song.frames, windows)
    generated, valid = features(p, windows)
    result = {}
    for method in VIEWS:
        templates = gallery.templates(notes, method)
        raw = retrieve(true, ok, templates)
        pred = retrieve(generated, valid, templates)
        high = notes >= 72
        result[method] = dict(all=compare_labels(labels, raw, pred),
                              high=compare_labels(labels[high], raw[high], pred[high]))
    return dict(results=result, mae_db=float((abs(true-generated)*train.DB).mean()))


def pitch_outcomes(audio, row, items, plan):
    """Keep every inner note window. Stratify by recorded strength only."""
    hz, t, err = chk.measure_pitch(audio, plan)
    idx = np.maximum(0, np.searchsorted([m.start for m in items], t, side="right")-1)
    age = t-np.array([m.start for m in items])[idx]
    left = np.array([m.end for m in items])[idx]-t
    selected = (age >= .080*SR) & (left > .080*SR)
    p = row.frames
    strong = (p[:, ac.STRENGTH] >= .8) & (p[:, ac.LEVEL] > np.log(.008)/5)
    count = np.lib.stride_tricks.sliding_window_view(strong, SR//20//HOP)[::2].sum(1)
    if len(count) != len(hz) or plan.lead != 0:
        raise ValueError("Misaligned reference and waveform")
    result = {}
    for key, z in (("all", selected), ("stable", selected & (count == 10)),
                   ("partial", selected & (count > 0) & (count < 10)), ("weak", selected & (count == 0))):
        result[key] = dict(total=int(z.sum()), hit=int((err[z] <= 50).sum()),
                           missed=int((~np.isfinite(err[z])).sum()), octave=int((abs(err[z]-1200) <= 50).sum()))
    return result


def candidate_frames(arm, frame, temporal, typical, plan):
    if arm in ("frame", "temporal", "typical"):
        return dict(frame=frame, temporal=temporal, typical=typical)[arm]
    if arm not in ARMS:
        raise ValueError("Unknown acoustic candidate")
    if arm == "average":
        return am.controls((am.target(frame)+am.target(temporal))*.5, plan)
    return perf.calibrated(plan, frame, temporal, typical, shape=.85 if arm == "blend" else .70,
                           sharpen=arm == "sharp")


def summary(records):
    result = {}
    for arm in next(iter(records.values())):
        rows = [s[arm] for s in records.values()]
        mean = {k:float(np.mean([r["targets"][k] for r in rows]))
                for k in ("score", "level_db", "strength", "periodic_f1", "envelope_db", "bands_db")}
        mean["vowel_mae_db"] = float(np.mean([r["vowels"]["mae_db"] for r in rows]))
        for method in VIEWS:
            mean[method] = {}
            for key in ("all", "high"):
                group = [r["vowels"]["results"][method][key] for r in rows]
                mean[method][key] = {k:np.sum([i[k] for i in group], axis=0).tolist() for k in group[0]}
        if "pitch" in rows[0]:
            mean["pitch"] = {k:{col:sum(r["pitch"][k][col] for r in rows)
                                for col in ("total", "hit", "missed", "octave")}
                             for k in rows[0]["pitch"]}
            mean["peak"] = max(r["peak"] for r in rows)
        result[arm] = mean
    return result


def audit(args):
    gallery = Gallery(songs.read(args.data, "train"))
    frame = perf.ScoreVoice(args.frame, args.timing, args.tuner, args.device)
    temporal = perf.ScoreVoice(args.temporal, args.timing, args.tuner, args.device)
    if (frame.proof != temporal.proof or frame.proof["panel"] != sha256(args.data/"index.json")
            or frame.proof["splits"] != songs.split()
            or not np.array_equal(frame.prior.table, temporal.prior.table)):
        raise ValueError("Compare priors with the same training set, timing and feature versions")
    codec = V2Codec(args.checkpoint, args.device) if args.render else None
    textures = {}
    if codec is not None:
        for k in args.textures:
            path = (args.flow if k.startswith("flow") else
                    args.gaussian if k in ("mean", "gaussian") else None)
            textures[k] = code_texture.load(codec, k, path)
    records = {}
    for song in songs.read(args.data, args.split):
        items = attacks(song).items
        plan, written = train.plan_song(items, len(song.frames), frame.timing, frame.tuner)
        row = train.Row(song.key, plan, written, song.frames)
        prediction = perf.from_plan(plan, items, frame.timing.predict(items), frame.prior)
        f, t = prediction.controls, temporal.prior.predict(plan)
        b = frame.prior.predict(plan, use_model=False)
        values = {}

        def evaluate(x):
            return dict(vowels=classify(song, x, gallery), targets=train.measure(row, x))

        for name in args.arms:
            p = candidate_frames(name, f, t, b, plan)
            values[name] = evaluate(p)
            if name in args.render:
                for texture, generator in textures.items():
                    y = perf.synthesize(codec, replace(prediction, controls=p), kind=generator)
                    pitch = pitch_outcomes(y, row, items, plan)
                    observed = ac.analyze(y, version=ac.REFINED)
                    values[name+"/"+texture] = dict(**evaluate(observed), pitch=pitch, peak=float(abs(y).max()))
                    print(song.key, name, texture, pitch["stable"], flush=True)
        records[song.key] = values
    return dict(split=args.split, train_counts=gallery.sizes.tolist(), frames=sha256(args.frame),
                temporal=sha256(args.temporal), provenance=frame.proof, device=args.device,
                checkpoint=codec.checkpoint if codec else None, torch=str(torch.__version__),
                predictors={k:v.fingerprint for k, v in textures.items() if isinstance(v, code_texture.Generated)},
                texture_code=sha256(Path(code_texture.__file__)),
                numpy=np.__version__, threads=torch.get_num_threads(), summary=summary(records),
                songs=records, script=sha256(Path(__file__)), meter=sha256(Path(chk.__file__)),
                performance=sha256(Path(perf.__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "frame", "temporal", "timing", "tuner", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--render", nargs="+", choices=ARMS, default=[])
    parser.add_argument("--textures", nargs="+", choices=code_texture.CHOICES, default=["noise"])
    parser.add_argument("--gaussian", type=Path)
    parser.add_argument("--flow", type=Path)
    a = parser.parse_args()
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or a.threads < 1
            or not set(a.render).issubset(a.arms) or (a.render and not a.checkpoint)
            or any(len(set(x)) != len(x) for x in (a.render, a.arms, a.textures))
            or bool(a.gaussian) != any(x in ("mean", "gaussian") for x in a.textures)
            or bool(a.flow) != any(x.startswith("flow") for x in a.textures)):
        parser.error("Use distinct cases, fresh output and a matching checkpoint for waveform evaluation")
    torch.set_num_threads(a.threads)
    report = audit(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    for arm, row in report["summary"].items():
        print(arm, round(row["score"], 4), round(row["vowel_mae_db"], 3),
              [row[v]["all"]["correct"] for v in VIEWS])
