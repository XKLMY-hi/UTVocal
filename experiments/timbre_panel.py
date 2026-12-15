"""Summarize pitch-matched vowel regions of two independent exercises per singer.

No model fitting or output audio. Select by source labels and measured stability,
before looking at similarity scores. Never score the official test singers.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from utvocal import analysis_v2 as ac
from utvocal.pretrain import corpus, features
from utvocal.provenance import sha256


VOWELS = "aiueo"
TASKS = ("arpeggios", "scales")
STYLES = ("slow_piano","slow_forte","fast_piano","fast_forte")
WINDOW = 16  # 80 ms
CENTER = np.arange(42, 85, 3)


def summaries(p):
    """One representative per take and three-semitone bin, with no duplicate votes."""
    n = (len(p)-WINDOW)//4+1
    if n <= 0:
        return
    view = np.lib.stride_tricks.sliding_window_view(
        p, WINDOW, axis=0)[::4].transpose(0,2,1)
    pitch = view[...,ac.PITCH]
    stable = ((view[...,ac.STRENGTH].min(1) >= .9)
              & (view[...,ac.LEVEL].min(1) > np.log(.015)/5)
              & (np.ptp(pitch,1) < 85))
    midi = 69+pitch.mean(1)/100
    for anchor in CENTER:
        selected = stable & (abs(midi-anchor) < 1.5)
        if selected.any():
            # Adjacent windows overlap. Aggregate the union once per source frame.
            coverage = np.zeros(len(p)+1, int)
            starts = np.flatnonzero(selected)*4
            coverage[starts] = 1
            coverage[starts+WINDOW] -= 1
            values = p[coverage.cumsum()[:-1] > 0]
            env = values[:,ac.ENV].astype(float)
            yield dict(anchor=int(anchor), frames=len(values), pitch=float(np.mean(values[:,ac.PITCH])),
                       strength=float(values[:,ac.STRENGTH].mean()), envelope=env.mean(0).tolist(),
                       envelope_sd=env.std(0).tolist())


def build(folder, controls):
    # This probe only reads the frame store. Check its full hash, manifest and
    # analysis code. The companion corpus audit verifies the PCM separately.
    meta, _, frames = features.load(folder, controls, full=True, verify=False)
    side = json.loads((controls/"features.json").read_text(encoding="utf8"))
    if sha256(controls/"frames.f32") != side["features_sha256"]:
        raise ValueError("Bad feature hash")
    stats = Counter()
    rows = []
    for item in meta["items"]:
        if item["split"] == "test" or not item["family"].startswith("vocalset/"):
            continue
        if (item["task"] not in TASKS or item["style"] not in STYLES
                or item["vowel"] not in tuple(VOWELS) or item["rail_fraction"]>.001):
            continue
        name = item["family"].split("/")[1]
        if name in corpus.TEST:
            raise ValueError("Test performer in development panel")
        values = frames[item["start"]:item["start"]+item["blocks"]].reshape(-1, ac.CHANNELS)
        data = list(summaries(values))
        stats["tried"] += 1
        if data:
            stats["used"] += 1
            rows.extend(dict(source=item["source_sha256"], split=item["split"], singer=name, task=item["task"],
                             style=item["style"], vowel=item["vowel"], **d) for d in data)
    return dict(features=sha256(controls/"features.json"), corpus=sha256(folder/"corpus.json"),
                credit=meta["credits"]["vocalset"], modifications="Pooled stable normalized envelope measurements",
                stats=stats, rows=rows)


def inventory(rows):
    for group in ("female","male"):
        singers = sorted({r["singer"] for r in rows if r["singer"].startswith(group)})
        print(group, singers)
        for anchor in CENTER:
            z = [r for r in rows if r["singer"] in singers and r["anchor"]==anchor]
            if not z:
                continue
            count = []
            for s in singers:
                pair = [set(r["vowel"] for r in z if r["singer"]==s and r["task"]==task) for task in TASKS]
                count.append(len(pair[0] & pair[1]))
            print(anchor, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(d.resolve()) for d in (args.data,args.features)):
        parser.error("Use a fresh output path outside the input stores")
    info = build(args.data, args.features)
    print(info["stats"], len(info["rows"]))
    inventory(info["rows"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, allow_nan=False)
