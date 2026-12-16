"""Frozen, per-corpus frame caches for joint Japanese acoustic experiments.

No user voicebank or evaluation-only corpus is a recognized input. Preserve
phone and score clocks independently, with provenance for each. Use only
complete original song partitions. Never use a test partition to fit statistics.
"""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from experiments import prepare_pitch
from utvocal import analysis_v2 as ac, periodicity, resampling, upper_pitch
from utvocal.dsp import HOP, SR
from utvocal.joint import recordings
from utvocal.pretrain import features
from utvocal.provenance import sha256


FORMAT = "utvocal.joint_cache.v1"
SIZE = {"nit":31, "pjs":100, "acv001":559}


def module(singer):
    if singer == "nit":
        from utvocal.joint import nit as adapter
    elif singer == "pjs":
        from utvocal.joint import pjs as adapter
    elif singer == "acv001":
        from utvocal.joint import acv as adapter
    else:
        raise ValueError("Unsupported acoustic cohort")
    return adapter


def stamp(singer):
    import sys
    from experiments import check_pitch, verify_extremes
    from utvocal.pretrain import nitech
    return {m.__name__:sha256(Path(m.__file__)) for m in (
        module(singer), recordings, nitech, ac, resampling, periodicity, upper_pitch, prepare_pitch,
        check_pitch, verify_extremes, sys.modules[__name__])}


@dataclass(frozen=True)
class Target:
    singer: str
    key: str
    song: str
    split: str
    source: str
    samples: int
    clock: str
    phones: tuple[recordings.Phone, ...]
    notes: tuple[recordings.Note, ...]
    frames: np.ndarray
    periodic: np.ndarray
    f0: np.ndarray

    def check(self):
        n = self.samples//HOP
        if (self.frames.shape != (n, ac.CHANNELS) or self.periodic.shape != (n, upper_pitch.LEGACY_DIM)
                or self.f0.shape != (1+(self.samples-prepare_pitch.WINDOW)//prepare_pitch.STEP, 2)
                or any(x.dtype != np.float32 for x in (self.frames, self.periodic, self.f0))
                or not np.isfinite(self.frames).all() or np.isinf(self.f0).any()
                or not np.isfinite(self.periodic).all() or self.periodic.min() < 0.
                or self.periodic.max() > 1. or not self.phones or self.phones[0].start
                or any(a.stop != b.start for a, b in zip(self.phones, self.phones[1:]))
                or abs(self.phones[-1].stop-self.samples) > SR//100
                or any(a.stop > b.start for a, b in zip(self.notes, self.notes[1:]))
                or self.clock not in ("written", "derived", "absent")
                or bool(self.notes) != (self.clock != "absent")):
            raise ValueError("Inconsistent cached targets")


def process(row):
    row.check()
    y = resampling.to_48k(row.audio, row.rate)
    gain = min(10., .80/float(abs(y).max()))
    x = np.asarray(y*gain, dtype="<f4")
    if abs(len(x)-row.samples) > 1:
        raise ValueError("Unexpected resampling ratio")
    padded = np.pad(x, (0, -len(x)%(4*HOP)))
    f0 = prepare_pitch.meters(x)
    frames = ac.analyze(padded, version=ac.REFINED)
    periodic = upper_pitch.analyze(padded, frames, first=upper_pitch.FIRST)
    n = len(x)//HOP
    target = Target(row.singer, row.key, row.song, row.split, row.source, len(x), row.clock,
                    row.phones, row.notes, frames[:n], periodic[:n], f0)
    target.check()
    proof = dict(song=row.song, split=row.split, source=row.source, clock=row.clock,
                 native_samples=len(row.audio), rate=row.rate, samples=len(x), peak_gain=gain,
                 pcm=hashlib.sha256(x).hexdigest(), notes=len(row.notes), phones=len(row.phones),
                 clipped=float((abs(row.audio) >= .999).mean()), diagnostics=row.diagnostics)
    return target, proof


def validate(singer, rows):
    adapter = module(singer)
    if (len(rows) != SIZE[singer] or {v["song"] for v in rows.values()} != set(adapter.SPLIT)
            or len({v["source"] for v in rows.values()}) != len(rows)
            or len({v["pcm"] for v in rows.values()}) != len(rows)):
        raise ValueError("Missing or duplicated source recordings")
    for k, v in rows.items():
        if (not re.fullmatch("[a-zA-Z0-9_]+", k) or v["split"] != adapter.SPLIT[v["song"]]
                or v["clock"] != ("derived" if singer == "acv001" else "written")
                or not all(re.fullmatch("[a-f0-9]{64}", v[x]) for x in ("pcm", "source", "sha256"))
                or v["samples"] < SR or v["clipped"] > .001):
            raise ValueError(f"Review {singer} song split or integrity for {k}")


def build(singer, rows, out, workers=1):
    adapter = module(singer)
    start = time.perf_counter()
    out.mkdir(exist_ok=False, parents=True)
    info = {}
    code = stamp(singer)
    for target, proof in features.ordered_map(process, rows, workers):
        key = target.key
        if target.singer != singer or key in info or not re.fullmatch("[a-zA-Z0-9_]+", key):
            raise ValueError("Inconsistent recording ID")
        path = out/(key+".npz")
        with path.open("xb") as f:
            np.savez(f, frames=target.frames, periodic=target.periodic, f0=target.f0,
                     phones=json.dumps([asdict(p) for p in target.phones], allow_nan=False),
                     notes=json.dumps([asdict(n) for n in target.notes], allow_nan=False))
        info[key] = dict(**proof, sha256=sha256(path))
        if len(info) == 1 or len(info)%10 == 0:
            print(singer, len(info), "/", SIZE[singer], round(time.perf_counter()-start, 2), flush=True)
    validate(singer, info)
    if code != stamp(singer):
        raise ValueError("Preprocessing code changed during extraction")
    result = dict(format=FORMAT, singer=singer, credit=adapter.CREDIT, code=code, rows=info, rate=SR, hop=HOP,
                  analysis=ac.REFINED, elapsed_s=time.perf_counter()-start,
                  changes="Mono 48 kHz resampling, peak normalization, 5 ms acoustic analysis, pitch tracks, label conversion")
    with (out/"index.json").open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2, ensure_ascii=False)
    return {k:dict(clips=n, seconds=sum(v["samples"] for v in info.values() if v["split"] == k)/SR)
            for k, n in Counter(v["split"] for v in info.values()).items()}


def manifest(path, singer):
    doc = json.loads((path/"index.json").read_text(encoding="utf8"))
    if (doc["format"] != FORMAT or doc["singer"] != singer or doc["code"] != stamp(singer)
            or doc["credit"] != module(singer).CREDIT or doc["analysis"] != ac.REFINED
            or doc["rate"] != SR or doc["hop"] != HOP):
        raise ValueError("Unknown or stale training cache")
    validate(singer, doc["rows"])
    return doc


def read(path, singer, split):
    if split not in ("train", "valid", "test"):
        raise ValueError("Unknown partition")
    for key, row in sorted(manifest(path, singer)["rows"].items()):
        if row["split"] != split:
            continue
        f = path/(key+".npz")
        if not f.resolve().is_relative_to(path.resolve()) or sha256(f) != row["sha256"]:
            raise ValueError("Changed aligned targets")
        with np.load(f, allow_pickle=False) as d:
            phones = tuple(recordings.Phone(**x) for x in json.loads(d["phones"].item()))
            notes = tuple(recordings.Note(**x) for x in json.loads(d["notes"].item()))
            target = Target(singer, key, row["song"], split, row["source"], row["samples"], row["clock"],
                            phones, notes, d["frames"], d["periodic"], d["f0"])
        if len(phones) != row["phones"] or len(notes) != row["notes"]:
            raise ValueError("Unexpected label count")
        target.check()
        yield target
