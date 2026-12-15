"""Stable, local VocalSet measurements for singer-disjoint transfer experiments.

One 80 ms interval per file and register. Group assignment precedes
measurement. The five reserved singers are never included in development.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from utvocal import analysis_v2 as ac
from utvocal.pretrain import features, corpus
from utvocal.provenance import sha256
from utvocal.timbre import centered


FORMAT = "utvocal.singer_study.v1"
VOWELS = "aiueo"
TASKS = ("arpeggios", "scales")
ORDINARY = ("slow_piano", "fast_piano", "slow_forte", "fast_forte")
EXTRA = ("straight", "belt", "breathy", "vibrato")
MODES = ("ordinary", *EXTRA)
ANCHORS = tuple(range(42, 85, 3))
WINDOW = 16
LIMITS = (0, len(ac.KNOTS), len(ac.KNOTS)+len(ac.EDGES)-1, len(ac.KNOTS)+len(ac.EDGES)+3)
WIDTH = LIMITS[-1]


def select(p):
    """Ignore spectral error and identity. Choose one stable window per anchor."""
    if p.ndim != 2 or p.shape[1] != ac.CHANNELS or not np.isfinite(p).all():
        raise ValueError("Invalid acoustic matrix")
    if len(p) < WINDOW:
        return
    frames = np.lib.stride_tricks.sliding_window_view(p, WINDOW, axis=0)[::4]
    span = np.ptp(frames[:, ac.PITCH], axis=-1)
    usable = ((span <= 100.) & (frames[:, ac.STRENGTH].min(-1) >= .85)
              & (frames[:, ac.LEVEL].min(-1) >= np.log(.01)/5))
    if not usable.any():
        return
    note = 69.+np.median(frames[:, ac.PITCH], axis=-1)/100.
    for center in ANCHORS:
        d = abs(note-center)
        valid = np.flatnonzero(usable & (d < 1.5))
        if len(valid):
            k = int(valid[np.argmin(d[valid]+.003*span[valid])])
            yield center, 4*k, float(note[k])


def summary(x):
    if len(x) != WINDOW:
        raise ValueError("Expected one stable 80 ms observation")
    curve = centered(x[:, ac.ENV])
    bands = x[:, ac.BANDS]-x[:, ac.LEVEL, None]
    return np.column_stack((curve, bands, x[:, ac.FLAT])).mean(0)


def allowed(split):
    if split == "test":
        return corpus.TEST
    if split == "valid":
        return corpus.VALID
    if split == "train":
        return corpus.SINGERS-corpus.TEST-corpus.VALID
    raise ValueError("Invalid split")


def build(data, controls, splits):
    meta, _, frames = features.load(data, controls, verify=False, full=True, version=ac.REFINED)
    side = json.loads((controls/"features.json").read_text(encoding="utf8"))
    if sha256(controls/"frames.f32") != side["features_sha256"]:
        raise ValueError("Invalid frame store")
    tracks, rows = [], []
    for item in meta["items"]:
        if (item["split"] not in splits or not item["family"].startswith("vocalset/")
                or item["style"] not in (*ORDINARY, *EXTRA) or item["task"] not in TASKS
                or item["vowel"] not in tuple(VOWELS) or item["rail_fraction"] > .001):
            continue
        singer = item["family"].split("/")[1]
        if singer not in allowed(item["split"]):
            raise ValueError("Singer outside declared partition")
        f = frames[item["start"]:item["start"]+item["blocks"]].reshape(-1, ac.CHANNELS)
        t = len(tracks)
        tracks.append(dict(singer=singer, vowel=item["vowel"], style=item["style"], split=item["split"],
                           source=item["source_sha256"], task=item["task"], frames=len(f)))
        for anchor, start, midi in select(f):
            rows.append(dict(track=t, anchor=anchor, start=start, midi=midi,
                             value=summary(f[start:start+WINDOW]).tolist()))
        if len(tracks) % 500 == 0:
            print("sources", len(tracks), "observations", len(rows), flush=True)
    return dict(format=FORMAT, partitions=list(splits), tracks=tracks, rows=rows,
                manifest=sha256(data/"corpus.json"), analysis=sha256(controls/"features.json"),
                script=sha256(Path(__file__)), version=ac.REFINED, credit=meta["credits"]["vocalset"],
                changes="Selected 80 ms vowel windows and summarized centered spectra and relative band levels")


def verify(info):
    if (info["format"] != FORMAT or info["version"] != ac.REFINED
            or info["partitions"] not in (["train", "valid"], ["test"])):
        raise ValueError("Invalid singer study format, version or partition")
    seen = set()
    tracks = info["tracks"]
    for t in tracks:
        if (t["split"] not in info["partitions"] or t["singer"] not in allowed(t["split"])
                or t["style"] not in (*ORDINARY, *EXTRA) or t["vowel"] not in tuple(VOWELS)
                or t["task"] not in TASKS or t["source"] in seen or len(t["source"]) != 64):
            raise ValueError("Unrecognized track or repeated audio")
        seen.add(t["source"])
    observed, singers = set(), set()
    for r in info["rows"]:
        t, k, a = r["track"], r["start"], r["anchor"]
        x = np.asarray(r["value"], float)
        if (type(t) is not int or not 0 <= t < len(tracks) or type(k) is not int
                or k < 0 or k % 4 or k+WINDOW > tracks[t]["frames"]
                or a not in ANCHORS or (t, a) in observed or not abs(r["midi"]-a) < 1.5
                or x.shape != (WIDTH,) or not np.isfinite(x).all()
                or abs(x[:LIMITS[1]].mean()) > 1.e-5):
            raise ValueError("Bad measurement or repeated source/register vote")
        observed.add((t, a))
        singers.add(tracks[t]["singer"])
    if singers != set.union(*(set(allowed(part)) for part in info["partitions"])):
        raise ValueError("Incomplete singer coverage")


@dataclass(frozen=True)
class Panel:
    names: tuple[str, ...]
    # Shape [singer, task, mode, register, vowel, channel]. Missing values
    # are zero with an explicit count of zero; no NaN enters a model.
    values: np.ndarray
    count: np.ndarray
    pitch: np.ndarray

    @property
    def support(self):
        return self.values[:, 0, 0]

    @property
    def query(self):
        return self.values[:, 1]


def aggregate(info, split):
    if split not in info["partitions"]:
        raise ValueError("This study lacks the requested split")
    names = tuple(sorted(allowed(split)))
    layout = (len(names), len(TASKS), len(MODES), len(ANCHORS), len(VOWELS))
    values = np.zeros((*layout, WIDTH))
    pitch = np.zeros(layout)
    counts = np.zeros(layout, int)
    for r in info["rows"]:
        t = info["tracks"][r["track"]]
        if t["split"] != split:
            continue
        mode = 0 if t["style"] in ORDINARY else MODES.index(t["style"])
        j = (names.index(t["singer"]), TASKS.index(t["task"]), mode,
             ANCHORS.index(r["anchor"]), VOWELS.index(t["vowel"]))
        values[j] += r["value"]
        pitch[j] += r["midi"]
        counts[j] += 1
    den = np.maximum(counts, 1)
    return Panel(names, values/den[..., None], counts, pitch/den)


def read(path):
    info = json.loads(path.read_text(encoding="utf8"))
    verify(info)
    return info


def describe(info):
    print("tracks", Counter(t["split"] for t in info["tracks"]))
    print("rows", Counter(info["tracks"][r["track"]]["split"] for r in info["rows"]))
    for split in info["partitions"]:
        p = aggregate(info, split)
        src = p.count[:, 0, 0].min(-1) > 0
        tgt = p.count[:, 1].min(-1) > 0
        for s, name in enumerate(p.names):
            print(name, [a for a, ok in zip(ANCHORS, src[s]) if ok],
                  [a for a, ok in zip(ANCHORS, tgt[s, 0]) if ok], tgt[s].sum(1).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reserved", action="store_true", help="Only prepare the five final evaluation singers")
    args = parser.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or any(args.out.resolve().is_relative_to(f.resolve()) for f in (args.data, args.features))):
        parser.error("Expected a fresh JSON destination outside the inputs")
    panel = build(args.data, args.features, ("test",) if args.reserved else ("train", "valid"))
    verify(panel)
    describe(panel)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(panel, f, allow_nan=False, separators=(",", ":"))
