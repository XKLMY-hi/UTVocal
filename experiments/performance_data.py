"""Local, per-song score and analysis data for the Japanese performance probes.

No PCM, predicted alignment, knowledge of other songs or fitted normalization
is needed to open a single song. Keep this derived data outside version control.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.prepare_pitch import notes, overlap
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.pretrain import features, nitech
from utvocal.provenance import sha256


FORMAT = "utvocal.performance.nit.v1"


def split():
    """Keep the original pitch study's partition fixed across performance tasks."""
    ids = np.array([s[-3:] for s in nitech.KEYS])
    order = np.random.default_rng(1821).permutation(ids)
    return dict(train=sorted(order[:19].tolist()), valid=sorted(order[19:25].tolist()),
                test=sorted(order[25:].tolist()))


@dataclass(frozen=True)
class Song:
    key: str
    samples: int
    source: str
    phones: tuple[nitech.Phone, ...]
    frames: np.ndarray

    def check(self):
        if (len(self.source) != 64 or not self.phones or self.samples < 4*HOP
                or self.frames.shape != (self.samples//(4*HOP)*4, ac.CHANNELS)
                or not np.isfinite(self.frames).all()):
            raise ValueError("Invalid performance target")
        prev = 0
        written = (0, 0, None)
        for p in self.phones:
            score = p.score_start, p.score_stop, p.midi
            if (p.start != prev or p.stop <= prev or not p.symbol or p.score_start >= p.score_stop
                    or (score != written and p.score_start != written[1])
                    or (p.midi is not None and not 0 <= p.midi <= 127)):
                raise ValueError("Missing or overlapping phones or score labels")
            prev, written = p.stop, score
        if abs(prev-self.samples) > 120 or abs(written[1]-self.samples) > 3600:
            raise ValueError("Acoustic and notated timelines have different lengths")

    def frame_times(self):
        return np.arange(len(self.frames))*HOP+HOP//2


def build(raw, data, controls, out):
    if out.exists() or any(out.resolve().is_relative_to(x.resolve()) for x in (raw, data, controls)):
        raise ValueError("Use a new output directory outside the inputs")
    meta, _, frames = features.load(data, controls, verify=False, full=True, version=ac.REFINED)
    info = json.loads((controls/"features.json").read_text(encoding="utf8"))
    if sha256(controls/"frames.f32") != info["features_sha256"]:
        raise ValueError("Feature hash mismatch")
    records = {r["id"]:r for r in meta["items"] if r["family"] == nitech.FAMILY}
    out.mkdir(parents=True)
    rows, grids = {}, {}
    for stem, source, x, phones in nitech.load(raw/nitech.ARCHIVE):
        row = records["nitech/"+stem+".raw"]
        key = stem[-3:]
        if (row["source_sha256"] != source or row["samples"] != len(x)
                or row["rate"] != SR or row["split"] != "train" or key in rows):
            raise ValueError("Mismatched NIT waveform")
        params = frames[row["start"]:row["start"]+row["blocks"]].reshape(-1, ac.CHANNELS)
        Song(key, len(x), source, phones, params).check()
        grids[key] = notes(phones)
        path = out/(key+".npz")
        with path.open("xb") as file:
            np.savez(file, params=params, phones=json.dumps([asdict(p) for p in phones]),
                     samples=len(x), source=source, key=key)
        rows[key] = dict(sha256=sha256(path), source=source, notes=len(grids[key]))
    duplicate = overlap(grids)
    if duplicate:
        raise ValueError("Review shared eight-note sequences before fitting")
    result = dict(format=FORMAT, split=split(), credit=nitech.CREDIT, archive=nitech.SHA,
                  corpus=sha256(data/"corpus.json"), features=sha256(controls/"features.json"),
                  extractor=ac.REFINED, rows=rows, shared_eight_notes=duplicate,
                  modifications="Score and recorded time labels plus normalized 5 ms acoustic features")
    with (out/"index.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


def read(path, part):
    """Load only the selected partition. Never fit with validation/test statistics."""
    meta = json.loads((path/"index.json").read_text(encoding="utf8"))
    groups = split()
    if (meta["format"] != FORMAT or meta["credit"] != nitech.CREDIT or meta["archive"] != nitech.SHA
            or meta["split"] != groups or meta["extractor"] != ac.REFINED or meta["shared_eight_notes"]
            or sorted(meta["rows"]) != sorted(sum(groups.values(), []))
            or len({s["source"] for s in meta["rows"].values()}) != len(nitech.KEYS)):
        raise ValueError("Invalid performance data manifest")
    songs = []
    for key in groups[part]:
        filename = path/(key+".npz")
        record = meta["rows"][key]
        if sha256(filename) != record["sha256"]:
            raise ValueError("Changed song data")
        with np.load(filename, allow_pickle=False) as x:
            phones = tuple(nitech.Phone(**p) for p in json.loads(x["phones"].item()))
            song = Song(x["key"].item(), x["samples"].item(), x["source"].item(), phones, x["params"])
        if song.key != key or song.source != record["source"] or len(notes(phones)) != record["notes"]:
            raise ValueError("Wrong song or note count")
        song.check()
        songs.append(song)
    return songs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.raw, args.data, args.features, args.out)
    for part, ids in report["split"].items():
        print(part, len(ids), "songs", sum(report["rows"][k]["notes"] for k in ids), "notes")
