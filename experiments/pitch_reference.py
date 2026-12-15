"""Compare the two frozen pitch analyzers to all vocadito F0 annotations.

No fitting. Read the original archive directly, produce aggregate numbers
and per-track counts only, never ingest lyrics or note annotations.
"""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from utvocal import analysis_v2 as ac, periodicity, resampling
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256


CREDIT = dict(title="vocadito: A dataset of solo vocals with f0, note, and lyric Annotations",
              authors=["Rachel Bittner", "Katherine Pasalo", "Juan José Bosch",
                       "Gabriel Meseguer Brocal", "David Rubinstein"],
              license="CC BY 4.0", url="https://zenodo.org/records/5578259",
              license_url="https://creativecommons.org/licenses/by/4.0/",
              changes="Resampling, analysis and numerical evaluation against the supplied F0 tracks")
HASH = "9f5a067d97ebccf5caa511c1238c476be11051d1f609527e86c3702b37601f33"
COUNTS = ("total", "voiced", "true_voiced", "false_voiced", "correct", "octave", "other", "unvoiced")
METHODS = ("original", "refined", "original_half", "refined_half")


def tracks(path):
    if path.stat().st_size != 58503561 or sha256(path) != HASH:
        raise ValueError("Expected the pinned vocadito.zip archive")
    with zipfile.ZipFile(path) as z:
        ids = z.read("zenodo_data/vocadito_metadata.csv").decode("utf8")
        rows = list(csv.DictReader(io.StringIO(ids)))
        if (len(rows) != 40 or {int(r["track_id"]) for r in rows} != set(range(1, 41))
                or len({r["singer_id"] for r in rows}) != 29):
            raise ValueError("Unexpected coverage")
        for row in rows:
            key = "vocadito_"+row["track_id"]
            x, rate = sf.read(io.BytesIO(z.read("zenodo_data/Audio/"+key+".wav")), dtype="float32")
            ref = np.loadtxt(io.BytesIO(z.read("zenodo_data/Annotations/F0/"+key+"_f0.csv")), delimiter=",")
            if (x.ndim != 1 or rate != 44100 or not np.isfinite(x).all() or len(x) < rate
                    or ref.ndim != 2 or ref.shape[1] != 2 or len(ref) != (len(x)+255)//256
                    or not np.isfinite(ref).all() or (ref[:, 1] < 0).any()
                    or not np.allclose(ref[:, 0], np.arange(len(ref))*256/rate, rtol=0., atol=1.e-9)):
                raise ValueError("Unexpected source clock or invalid F0 reference")
            yield key, row["singer_id"], resampling.to_48k(x, rate), ref


def align(p, times, *, half=False):
    """Nearest 5 ms center at each reference timestamp. Do not interpolate through silence."""
    index = np.floor(times*(SR//HOP)).astype(int)
    if (np.min(index) < 0 or np.max(index) >= len(p)
            or p.ndim != 2 or p.shape[1] != ac.CHANNELS or not np.isfinite(p).all()):
        raise ValueError("Inconsistent frame grid")
    hz = 440*np.exp2(p[index, ac.PITCH].astype(float)/1200)
    valid = p[index, ac.ACTIVE] > .5
    if half:
        valid &= p[index, ac.STRENGTH] >= .5
    return np.where(valid, hz, 0.)


def compare(y, target):
    if (y.ndim != 1 or y.shape != target.shape or not len(y) or not np.isfinite(y).all()
            or not np.isfinite(target).all() or (y < 0).any() or (target < 0).any()):
        raise ValueError("Expected paired finite nonnegative F0")
    gt = target > 0
    pred = y > 0
    both = gt & pred
    err = np.full(len(y), np.inf)
    err[both] = abs(1200*np.log2(y[both]/target[both]))
    hit = err <= 50
    octave = abs(err-1200) <= 50
    counts = dict(total=len(y), voiced=int(gt.sum()), true_voiced=int(both.sum()),
                  false_voiced=int((~gt & pred).sum()), correct=int(hit.sum()), octave=int(octave.sum()),
                  other=int((both & ~hit & ~octave).sum()), unvoiced=int((~gt & ~pred).sum()))
    return counts, err


def measures(rows):
    c = {k:sum(r[k] for r in rows) for k in COUNTS}
    if (c["voiced"]+c["false_voiced"]+c["unvoiced"] != c["total"]
            or c["correct"]+c["octave"]+c["other"] != c["true_voiced"]):
        raise ValueError("Inconsistent pitch accounting")
    positive = c["true_voiced"]+c["false_voiced"]
    c.update(recall=c["true_voiced"]/max(1, c["voiced"]),
             precision=c["true_voiced"]/max(1, positive),
             pitch50=c["correct"]/max(1, c["voiced"]),
             overall=(c["correct"]+c["unvoiced"])/max(1, c["total"]))
    return c


def paired(records, before, after, *, seed=9021, reps=4096):
    """Equal singer weights. Resample singers together with all their tracks."""
    singers = sorted({r["singer"] for r in records})
    delta = []
    for name in singers:
        rows = [r for r in records if r["singer"] == name]
        a, b = [measures([r[key] for r in rows]) for key in (before, after)]
        delta.append([b[k]-a[k] for k in ("pitch50", "overall")])
    x = np.asarray(delta)
    indices = np.random.default_rng(seed).integers(len(x), size=(reps, len(x)))
    interval = np.quantile(x[indices].mean(axis=1), [.025, .975], axis=0)
    return {k:dict(delta=float(x[:, j].mean()), interval=interval[:, j].tolist(),
                   improved=int((x[:, j] > 0).sum()), worse=int((x[:, j] < 0).sum()),
                   singers=len(x), seed=seed, draws=reps)
            for j, k in enumerate(("pitch50", "overall"))}


def evaluate(path):
    records = []
    errors = {k:[] for k in METHODS}
    for key, singer, x, ref in tracks(path):
        x = np.pad(x, (0, -len(x) % (4*HOP)))
        item = dict(track=key, singer=singer)
        for method, version in (("original", ac.VERSION), ("refined", ac.REFINED)):
            p = ac.analyze(x, version=version)
            for half in (False, True):
                name = method+("_half" if half else "")
                predicted = align(p, ref[:, 0], half=half)
                score, e = compare(predicted, ref[:, 1])
                item[name] = score
                errors[name].append(e)
        old, new = [errors[k][-1] <= 50 for k in METHODS[:2]]
        item.update(gained=int((new & ~old).sum()), lost=int((old & ~new).sum()))
        records.append(item)
        print(key, item["gained"], item["lost"], flush=True)
    summary = {}
    for method in METHODS:
        counts = measures([r[method] for r in records])
        err = np.concatenate(errors[method])
        a, b = np.quantile(err[np.isfinite(err)], [.5, .95])
        summary[method] = dict(counts, median_abs=float(a), p95_abs=float(b))
    if (summary["original"]["total"], summary["original"]["voiced"]) != (140782, 92966):
        raise ValueError("Incomplete external F0 evaluation")
    return dict(summary=summary, tracks=records, credit=CREDIT, archive=HASH,
                corrected=paired(records, "original", "refined"),
                gate=paired(records, "refined", "refined_half"),
                numpy=np.__version__, resampler=resampling.VERSION, script=sha256(Path(__file__)),
                analysis=sha256(Path(ac.__file__)), periodicity=sha256(Path(periodicity.__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json":
        parser.error("Expected a fresh JSON destination")
    report = evaluate(a.archive)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(json.dumps(report["summary"], indent=2))
