"""Inventory song partitions and possible duplicates before learning any joint models.

No predictor or fit. All rows receive integrity and split checks. Pitch diagnostics
use training songs only and never change the written score. ACV derived pitches
are never interpreted as notated pitch supervision.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import aligned_cache as cache, prepare_pitch
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR
from utvocal.provenance import sha256


COHORTS = tuple(cache.SIZE)
SPLITS = ("train", "valid", "test")


def training_coverage(target):
    frames = target.frames
    phones = Counter(p.symbol for p in target.phones)
    clipped = int((frames[:, ac.LEVEL] >= 0.).sum())
    periodic = int((frames[:, ac.STRENGTH] >= .8).sum())
    grid = np.asarray([(n.start, n.stop, n.midi) for n in target.notes if n.midi is not None])
    summary = dict(phones=phones, frames=len(frames), periodic=periodic, high_level=clipped)
    if target.split != "train":
        raise ValueError("Diagnostic measures are for training only")
    if target.clock == "written":
        try:
            summary["pitch"] = prepare_pitch.coverage(grid, target.f0)
        except ValueError:
            summary["pitch"] = None
    return summary


def repeated(items, length):
    """Shared exact substrings, counting distinct strings per pair of recordings."""
    index = defaultdict(set)
    for key, seq in items.items():
        for i in range(len(seq)-length+1):
            index[tuple(seq[i:i+length])].add(key)
    matches = Counter((a, b) for ids in index.values() for a in ids for b in ids if a < b)
    return [dict(first=a, second=b, matches=n) for (a, b), n in sorted(matches.items())]


def acoustic_codes(frames):
    """A coarse screen for copied aligned excerpts at 25 ms strides.

    Relative low, mid, high band levels are rounded to 1 dB. Leave silence
    empty. This will miss changed timing and nonaligned or mixed excerpts.
    """
    size = len(frames)//5
    x = frames[:size*5].reshape(size, 5, -1)
    level = x[:, :, ac.LEVEL].mean(1)
    bands = x[:, :, ac.BANDS][:, :, [0, 2, 4]].mean(1)
    rows = np.rint((bands-level[:, None])*50/np.log(10.)).clip(-127, 0).astype(np.int8)
    rows[level < np.log(.003)/5.] = 1
    return [row.tobytes() for row in rows]


def acoustic_windows(target):
    seq = acoustic_codes(target.frames)
    silence = bytes((1, 1, 1))
    for start in range(len(seq)-19):
        part = seq[start:start+20]
        if part.count(silence) <= 4:
            yield hashlib.blake2b(b"".join(part), digest_size=12).digest()


def scan(root, cohorts):
    if len(set(cohorts)) != len(cohorts) or not cohorts:
        raise ValueError("Provide distinct cohorts")
    metadata, ids, grids, symbols, training, index = {}, {}, {}, {}, {}, {}
    unique, fragments = set(), defaultdict(set)
    for singer in cohorts:
        path = root/singer
        doc = cache.manifest(path, singer)
        totals = {}
        metadata[singer] = dict(sha256=sha256(path/"index.json"), credit=doc["credit"], totals=totals)
        for split in SPLITS:
            songs = set()
            counts = Counter()
            for row in cache.read(path, singer, split):
                key = singer+"/"+row.key
                if row.source in unique or doc["rows"][row.key]["pcm"] in unique:
                    raise ValueError("Duplicate waveform across collections")
                unique.update((row.source, doc["rows"][row.key]["pcm"]))
                ids[key] = (singer, row.song, split)
                songs.add(row.song)
                counts.update(clips=1, samples=row.samples, frames=len(row.frames), phones=len(row.phones),
                              events=len(row.notes), pitched=sum(n.midi is not None for n in row.notes))
                symbols[key] = [p.symbol for p in row.phones if p.symbol not in
                                ("pau", "sil", "br", "SP", "AP", "silB", "silE")]
                grid = [(n.start, n.stop, n.midi) for n in row.notes if n.midi is not None]
                grids[key] = np.array(grid, dtype=float).reshape(-1, 3)
                for sig in acoustic_windows(row):
                    previous = index.setdefault(sig, key)
                    if previous != key:
                        fragments[sig].update((previous, key))
                if split == "train":
                    training[key] = training_coverage(row)
            totals[split] = dict(counts, songs=len(songs), seconds=counts["samples"]/SR)
    duplicates = Counter((a, b) for keys in fragments.values() for a in keys for b in keys if a < b)
    screens = dict(relative_melody_8=prepare_pitch.overlap(grids), exact_phones_16=repeated(symbols, 16),
                   band_excerpt_500ms=[dict(first=a, second=b, matches=n) for (a, b), n in sorted(duplicates.items())])
    for rows in screens.values():
        for r in rows:
            a, b = ids[r["first"]], ids[r["second"]]
            r.update(cross_song=a[:2] != b[:2], cross_split=a[2] != b[2])
    return dict(cohorts=metadata, screens=screens, train=training)


def summarize(doc):
    for label, rows in doc["screens"].items():
        print(label, len(rows), "pairs,", sum(x["cross_song"] for x in rows), "cross songs,",
              sum(x["cross_split"] for x in rows), "cross partitions")
        for row in [x for x in rows if x["cross_split"]][:5]:
            print(row)
    for singer, meta in doc["cohorts"].items():
        print(singer, meta["totals"])
        train = [v for k, v in doc["train"].items() if k.startswith(singer+"/")]
        print(sum((Counter(x["phones"]) for x in train), Counter()))
        if "pitch" in train[0]:
            clean = [x["pitch"] for x in train if x["pitch"] is not None]
            levels = [x["median_abs_center"] for x in clean]
            print("median absolute cents per song, training", len(clean), np.percentile(levels, (10, 50, 90, 100)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--singers", choices=COHORTS, nargs="+", default=COHORTS)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        ap.error("Use a fresh report outside the cache")
    report = scan(args.data, args.singers)
    summarize(report)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, ensure_ascii=False, indent=2)
