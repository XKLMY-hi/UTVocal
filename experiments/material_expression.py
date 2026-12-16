"""Numerical interventions on an unpitched UTAU bank. No waveform exports."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import material_audit as audit
from utvocal import expression as ex, material_effects as fx, phrase, score
from utvocal.dsp import SR
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


# Positive minus negative. These metrics are signal proxies only.
GOAL = dict(tension=("brightness_db", 1), effort=("rms_db", 1), pressure=("crest_db", -1),
            gender=("centroid_hz", 1), breath=("flatness_db", 1))


def features(y):
    x = np.asarray(y, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) < 1536 or np.linalg.norm(x) < 1.e-7:
        raise ValueError("Expected a non-silent material recording")
    frame = np.lib.stride_tricks.sliding_window_view(x, 1536)[::384]
    power = abs(np.fft.rfft(frame*np.hanning(1536)))**2
    hz = np.fft.rfftfreq(1536, 1./SR)
    overall = power.sum(0)
    def db(v):
        return float(10.*np.log10(max(float(v), 1.e-16)))
    def band(a, b):
        return db(overall[(hz >= a) & (hz < b)].sum())
    mid = power[:, (hz >= 350.) & (hz < 16000.)]
    mean = mid.mean(1, keepdims=True)
    scaled = mid/mean.clip(1.e-12)
    flat = 10.*np.log10(scaled.clip(1.e-8)).mean(1)
    energy = np.cumsum(x*x)
    rms = db(energy[-1]/len(x))
    peak = float(abs(x).max())
    return dict(rms_db=rms, crest_db=db(peak**2)-rms,
                brightness_db=band(4200., 15000.)-band(150., 1800.),
                centroid_hz=float(overall@hz/max(1.e-12, overall.sum())),
                flatness_db=float(np.average(flat, weights=mean[:, 0].clip(1.e-12))),
                onset_ms=float(np.searchsorted(energy, .1*energy[-1])*1000/SR), peak=peak)


def intervened(engine, s):
    p = engine.prepare(s, flat=True)
    y = engine.render(p)
    reference = features(y)
    evidence = {}
    for axis in ex.NAMES:
        arm = {}
        for level in (-1., 1.):
            e = ex.Expression.compile(s, p.lead, {axis:level})
            z = engine.render(p, expression=e, material_effects=True)
            if not np.array_equal(z, engine.render(p, p.pitch+1200, expression=e, material_effects=True)):
                raise ValueError("Effect depended on target pitch")
            arm[level] = features(z)
        difference = {key:arm[1.][key]-arm[-1.][key] for key in reference}
        evidence[axis] = dict(delta=difference, peak=max(arm[1.]["peak"], arm[-1.]["peak"]),
                              onset_drift=max(abs(r["onset_ms"]-reference["onset_ms"]) for r in arm.values()))
    if not np.array_equal(y, engine.render(p)):
        raise ValueError("A local effect changed cached material")
    return dict(base=reference, axes=evidence)


def summarize(records):
    result = {}
    for key, (metric, direction) in GOAL.items():
        entries = [q["axes"][key] for q in records]
        deltas = {param:[e["delta"][param] for e in entries] for param in entries[0]["delta"]}
        ok = sum(1 for v in deltas[metric] if v*direction > 0.)
        result[key] = dict(correct=ok, n=len(entries), median={p:float(np.median(v)) for p, v in deltas.items()},
                           peak=max(e["peak"] for e in entries),
                           clipped=sum(e["peak"] > 1. for e in entries),
                           drift_p95_ms=float(np.percentile([e["onset_drift"] for e in entries], 95.)))
    return result


def benchmark(engine, items, runs):
    # Five seconds from score zero. A 100 ms initial rest accommodates
    # uncompressed preutterance. No WAV or alias lookup in the timed interval.
    notes = tuple(score.Note("?"+items[i*len(items)//10]["alias"], 64, 4800+23520*i,
                             4800+23520*(i+1)) for i in range(10))
    s = score.Score(notes, 5*SR)
    p = engine.prepare(s, flat=True)
    if p.lead or p.samples != 5*SR:
        raise ValueError("Preutterance outside the benchmark window")
    curves = {name:[[0., -.45], [900., .45], [2000., 0.], [3000., -.45], [5000., .45]]
              for name in ex.NAMES}
    gesture = ex.Expression.compile(s, 0, curves)
    def render():
        return engine.render(p, expression=gesture, material_effects=True)
    y = render()
    values = []
    for _ in range(runs):
        start = time.perf_counter()
        z = render()
        values.append((time.perf_counter()-start)*1000.)
        if not np.array_equal(z, y):
            raise ValueError("Non-reproducible phrase output")
    return dict(runs=runs, samples=len(y), notes=len(notes), peak=float(abs(y).max()),
                median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)), times_ms=values)


def run(args):
    model = V2Codec(args.checkpoint, args.device, mode="material")
    records, groups = [], defaultdict(list)
    with audit.open_bank(args.archive) as (root, inventory):
        engine = phrase.PhraseRenderer(root, model, encoding="cp932")
        unique = {}
        for r in inventory["entries"]:
            unique.setdefault((r["wav"], r["start_sample"], r["end_sample"]), r)
        if len(unique) != 86:
            raise ValueError("Unexpected intervals")
        selected = [r for _, r in sorted(unique.items())]
        for r in selected:
            family = r["wav"].split("/")[0]
            samples = round((r["end_sample"]-r["start_sample"])*SR/inventory["audio"][r["wav"]]["sample_rate"])
            length = samples-round(r["preutterance_ms"]*SR/1000)
            s = score.Score((score.Note("?"+r["alias"], 64, 0, length),), length)
            result = intervened(engine, s)
            groups[family].append(result)
            records.append(dict(family=family, source=sha256(root/r["wav"]), **result))
        latency = benchmark(engine, selected, args.runs) if args.runs else None
    return dict(credit=audit.AUTHORS, archive=audit.ANNE, codec=model.checkpoint, device=args.device,
                script=sha256(Path(__file__)), code={m.__name__:sha256(Path(m.__file__)) for m in (ex, fx, phrase)},
                summary={family:summarize(group) for family, group in dict(groups, all=records).items()},
                threads=torch.get_num_threads(), latency=latency, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "archive", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--runs", type=int, default=0)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json" or a.threads < 1 or a.runs < 0:
        p.error("Use a new JSON report path, positive threads and nonnegative repeat count")
    torch.set_num_threads(a.threads)
    report = run(a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(report, allow_nan=False, indent=2)
    with a.out.open("x", encoding="utf8") as f:
        f.write(content)
    print(report["summary"]["all"])
