"""Prepare a song-level pitch study with no audio, lyrics or model weights in the output.

Use the notated note clock as input. The phone boundaries measured on the
recording are used for integrity statistics only. Neither pitch tracker sees a score.
"""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.check_pitch import track
from experiments.verify_extremes import difference_pitch
from utvocal.dsp import HOP, SR
from utvocal.pretrain import nitech
from utvocal.provenance import sha256


FORMAT = "utvocal.pitch.supervision.v2"
WINDOW = SR//20
STEP = 2*HOP


def notes(labels):
    # Repeated rows share the exact notated interval, not necessarily a vowel.
    spans = [(a,b,m) for (a,b,m), _ in groupby(labels,
        key=lambda p:(p.score_start,p.score_stop,p.midi)) if m is not None]
    return np.asarray(spans, dtype="<i8")


def onsets(labels):
    # Coarse information also available from written kana. Do not pass the
    # measured length, onset delay, literal words or audio to the predictor.
    classes = ({"a","i","u","e","o"}, {"r","ry","n","ny","m","N","y","w"},
               {"g","b","d","z","j"}, {"k","ky","s","sh","p","py","t","ty","ts","ch","f","h","cl"})
    result = []
    for (_,_,midi), group in groupby(labels, key=lambda p:(p.score_start,p.score_stop,p.midi)):
        if midi is not None:
            sym = next((p.symbol for p in group if p.symbol not in ("br","pau","sil")),None)
            result.append(next((i for i,c in enumerate(classes) if sym in c), 4))
    return np.asarray(result,dtype=np.uint8)


def meters(x, chunk=150):
    if chunk<1 or len(x)<WINDOW:
        raise ValueError("Expected a positive batch and at least one pitch window")
    size = 1+(len(x)-WINDOW)//STEP
    values = []
    for start in range(0,size,chunk):
        end = min(size,start+chunk)
        part = x[start*STEP:(end-1)*STEP+WINDOW]
        raw = np.stack((track(part, max_hz=1200), difference_pitch(part)), axis=1)
        values.append(1200*np.log2(raw/440))
    cents = np.concatenate(values).astype("<f4")
    if cents.shape != (size, 2) or np.isinf(cents).any():
        raise ValueError("Incorrect meter grid")
    return cents


def coordinates(grid, times):
    k = grid[:,0].searchsorted(times, side="right")-1
    inside = (k>=0) & (times < grid[k,1])
    return k.clip(min=0), inside


def coverage(grid, curves):
    t = np.arange(len(curves))*STEP+WINDOW//2
    idx, on = coordinates(grid,t)
    agreed = abs(curves[:,0]-curves[:,1])<=35.
    good = on & agreed
    center = (t-grid[idx,0] >= .05*SR) & (grid[idx,1]-t >= .05*SR)
    observed = (curves[:,0]+curves[:,1])/2
    err = observed-100*(grid[idx,2]-69)
    if not (good & center).any():
        raise ValueError("No reliable voiced note centers")
    return dict(windows=len(t), notated=int(on.sum()), tracked=int((on & np.isfinite(curves[:,0])).sum()),
                agreed=int(good.sum()), rest_voiced=int((~on & agreed).sum()),
                center=int((good & center).sum()), over_octave=int((good & (abs(err)>1150)).sum()),
                median_bias=float(np.median(err[good & center])),
                median_abs_center=float(np.median(abs(err[good & center]))))


def overlap(grids, length=8):
    # Recordings of a transposed melody or a repeated excerpt should stay together.
    # Screen for shared interval and relative-duration sequences without using the audio.
    signatures = defaultdict(set)
    for key, grid in grids.items():
        for i in range(len(grid)-length+1):
            section = grid[i:i+length]
            durations = section[:,1]-section[:,0]
            rhythm = np.rint(24*np.log2(durations/durations[0])).astype(int)
            signature = (tuple(np.diff(section[:,2])),tuple(rhythm))
            signatures[signature].add(key)
    matches = defaultdict(int)
    for keys in signatures.values():
        for a in keys:
            for b in keys:
                if a < b:
                    matches[(a,b)] += 1
    return [dict(first=a, second=b, matches=count) for (a,b),count in sorted(matches.items())]


def prepare(raw, out):
    if out.exists() or out.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Use a new pitch panel outside the raw data")
    out.mkdir(parents=True)
    rows, grids = [], {}
    for name, source, x, phones in nitech.load(raw/nitech.ARCHIVE):
        grid = notes(phones)
        curves = meters(x)
        stats = coverage(grid,curves)
        key = name[-3:]
        grids[key] = grid
        path = out/(key+".npz")
        with path.open("xb") as stream:
            np.savez(stream, grid=grid, curves=curves, categories=onsets(phones))
        rows.append(dict(id=key, source=source, file_sha256=sha256(path), samples=len(x), phones=len(phones),
                         notes=len(grid), midi_min=int(grid[:,2].min()), midi_max=int(grid[:,2].max()),
                         mono_tail_samples=phones[-1].stop-len(x), score_tail_samples=phones[-1].score_stop-len(x),
                         stats=stats))
        print(key, len(grid), stats["agreed"], "/", stats["notated"], round(stats["median_abs_center"],1),
              flush=True)
    common = overlap(grids)
    meta = dict(format=FORMAT, credit=nitech.CREDIT, archive_sha256=nitech.SHA, step=STEP, window=WINDOW,
                modifications="Aligned score rows, measured pitch on original mono, no raw audio.",
                songs=rows, shared_eight_note_sequences=common)
    with (out/"pitch.json").open("x",encoding="utf8") as f:
        json.dump(meta, f, allow_nan=False, indent=2)
    print(len(rows), "songs,",sum(r["notes"] for r in rows),"pitched notes,", len(common),"similar pairs")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.out)
