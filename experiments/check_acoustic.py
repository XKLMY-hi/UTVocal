"""Assess score-only synthesis on entire NIT songs. No audio output or reference-waveform input."""

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import performance_data as songs, train_acoustic as training
from experiments.check_pitch import track
from experiments.fit_attacks import attacks
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.timbre import centered


def measure_pitch(y, plan):
    """Bound peak memory when evaluating long songs, with identical window centers."""
    stride, window = 2*HOP, SR//20
    n = (len(y)-window)//stride+1
    if n <= 0:
        raise ValueError("Expected at least one 50 ms measurement")
    width = 256
    values = []
    for j in range(0, n, width):
        stop = (min(n, j+width)-1)*stride+window
        values.append(track(y[j*stride:stop], max_hz=1200))
    hz = np.concatenate(values)
    times = np.arange(len(hz))*stride+window//2
    target = np.interp(times/HOP-.5, np.arange(len(plan.pitch)), plan.pitch)
    error = abs(1200*np.log2(hz/440)-target)
    return hz, times-plan.lead, error


def pitch_windows(y, prediction, items):
    _, t, error = measure_pitch(y, prediction.plan)
    report = {}
    i = np.maximum(0, np.searchsorted([m.start for m in items], t, side="right")-1)
    left = t-np.array([m.start for m in items])[i]
    right = np.array([m.end for m in items])[i]-t
    for margin in (0, 25, 80):
        valid = (left >= margin*(SR//1000)) & (right > margin*(SR//1000))
        local = error[valid]
        measured = local[np.isfinite(local)]
        report[str(margin)] = dict(n=len(local), detected=len(measured), hits=int((local <= 50).sum()),
                                   octave=int((abs(local-1200) <= 50).sum()),
                                   median_abs=float(np.median(measured)) if len(measured) else None)
    return report


def nuclei(song):
    """First annotated primary vowels only, with fixed evaluation windows.

    Reference positions come from the recorded clock. Only evaluation and
    construction of the training-set classifier use these positions.
    """
    t = song.frame_times()
    used = set()
    out = []
    for phone in song.phones:
        key = phone.score_start, phone.score_stop
        if phone.midi is None or key in used or phone.symbol not in tuple("aiueoN"):
            continue
        used.add(key)
        if phone.symbol == "N":
            continue
        # Keep the central 60%, up to 100 ms. Require 40 ms of stable audio.
        center = (phone.start+phone.stop)/2
        radius = min(.05*SR, .3*(phone.stop-phone.start))
        lo, hi = t.searchsorted([center-radius, center+radius])
        p = song.frames[lo:hi]
        if len(p) < 8 or p[:, ac.STRENGTH].min() < .8 or p[:, ac.LEVEL].min() < np.log(.008)/5:
            continue
        out.append(("aiueo".index(phone.symbol), int(lo), int(hi)))
    return out


def vowel_gallery(training_set):
    group = [[] for _ in range(5)]
    for song in training_set:
        for label, begin, end in nuclei(song):
            group[label].append(song.frames[begin:end, ac.ENV].mean(0))
    if any(len(a) == 0 for a in group):
        raise ValueError("No observed training windows for an entire vowel")
    return centered(np.stack([np.mean(a, 0) for a in group])), list(map(len, group))


def classify(song, p, gallery):
    matrix = np.zeros((5, 6), dtype=int)
    errors = []
    for label, begin, end in nuclei(song):
        env = centered(p[begin:end, ac.ENV].mean(0))
        truth = centered(song.frames[begin:end, ac.ENV].mean(0))
        errors.append(float(abs(env-truth).mean()*training.DB))
        d = abs(env-gallery).mean(-1)
        if ((d == d.min()).sum() != 1 or p[begin:end, ac.LEVEL].mean() < np.log(.008)/5
                or p[begin:end, ac.STRENGTH].mean() < .5):
            prediction = 5
        else:
            prediction = int(d.argmin())
        matrix[label, prediction] += 1
    return dict(total=int(matrix.sum()), correct=int(np.trace(matrix[:, :5])),
                unvoiced_or_tie=int(matrix[:, 5].sum()), matrix=matrix.tolist(),
                mae_db=float(np.mean(errors)) if errors else None)


def audit_output(codec, candidate, items, song, row, gallery, texture):
    if codec.device.type == "cuda":
        torch.cuda.synchronize(codec.device)
    start = time.perf_counter()
    y = perf.synthesize(codec, candidate, kind=texture)
    elapsed = time.perf_counter()-start
    if len(y) != len(song.frames)*HOP or not np.isfinite(y).all():
        raise ValueError("Wrong sample count or invalid waveform")
    reanalyzed = ac.analyze(y, version=ac.REFINED)
    return dict(seconds=elapsed, peak=float(abs(y).max()),
                pitch=pitch_windows(y, candidate, items),
                vowel=classify(song, reanalyzed, gallery), acoustic=training.measure(row, reanalyzed))


def summarize(records):
    per_song = list(records.values())
    result = {}
    for arm in per_song[0]:
        rows = [r[arm] for r in per_song]
        grid = np.sum([v["vowel"]["matrix"] for v in rows], axis=0)
        summary = dict(vowel_total=int(grid.sum()), vowel_correct=int(np.trace(grid[:, :5])),
                       unvoiced_or_tie=int(grid[:, 5].sum()), matrix=grid.tolist(),
                       vowel_mae_db=float(np.mean([v["vowel"]["mae_db"] for v in rows])))
        if "acoustic" in rows[0]:
            summary["acoustic"] = {k:float(np.mean([v["acoustic"][k] for v in rows]))
                                   for k in ("score", "level_db", "envelope_db", "bands_db",
                                             "strength", "periodic_f1")}
        if "pitch" in rows[0]:
            summary["pitch"] = {m:{k:sum(v["pitch"][m][k] for v in rows)
                                  for k in ("n", "hits", "detected", "octave")}
                                for m in rows[0]["pitch"]}
            summary["peak"] = max(v["peak"] for v in rows)
            summary["seconds"] = sum(v["seconds"] for v in rows)
        result[arm] = summary
    return result


def audit(data, acoustic, timing, tuner, checkpoint, device, split, textures):
    # Fixed classifier from training annotations. The acoustic prior and checkpoint
    # are frozen before evaluation. The NIT speaker is NOT a codec holdout singer.
    classifier, sizes = vowel_gallery(songs.read(data, "train"))
    prior = perf.ScoreVoice(acoustic, timing, tuner, device)
    if prior.proof["panel"] != sha256(data/"index.json") or prior.proof["splits"] != songs.split():
        raise ValueError("Inconsistent evaluation split")
    codec = V2Codec(checkpoint, device)
    records = {}
    for song in songs.read(data, split):
        items = attacks(song).items
        plan, written = training.plan_song(items, len(song.frames), prior.timing, prior.tuner)
        marks = prior.timing.predict(items)
        row = training.Row(song.key, plan, written, song.frames)
        values = dict(reference=dict(vowel=classify(song, song.frames, classifier)))
        for key in ("typical", "learned"):
            pred = perf.from_plan(plan, items, marks, prior.prior, use_model=key == "learned")
            values[key] = dict(vowel=classify(song, pred.controls, classifier),
                               acoustic=training.measure(row, pred.controls))
            for kind in textures:
                values[key+"/"+kind] = audit_output(codec, pred, items, song, row, classifier, kind)
                print(song.key, key, kind, values[key+"/"+kind]["pitch"]["80"], flush=True)
        records[song.key] = values
    return dict(split=split, training_gallery=sizes, prior=sha256(acoustic), provenance=prior.proof,
                checkpoint=codec.checkpoint, device=device, torch=str(torch.__version__),
                numpy=np.__version__, threads=torch.get_num_threads(), summary=summarize(records),
                songs=records, performance_code=sha256(Path(perf.__file__)), script=sha256(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "acoustic", "timing", "tuner", "checkpoint", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--textures", nargs="+", choices=("noise", "zero"), default=["zero", "noise"])
    a = parser.parse_args()
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or a.threads < 1
            or len(set(a.textures)) != len(a.textures)):
        parser.error("Use unique cases, a positive thread count and a fresh destination")
    torch.set_num_threads(a.threads)
    report = audit(a.data, a.acoustic, a.timing, a.tuner, a.checkpoint, a.device, a.split, a.textures)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for arm, row in report["summary"].items():
        print(arm, row["vowel_correct"], row["vowel_total"], round(row["vowel_mae_db"], 3))
