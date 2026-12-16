"""Check possible octave offsets directly in PJS v1.1 24-bit recording spectra.

No fitted values, targets or time corrections go back into a score. Report
one window per eligible note on the validation songs, including controls.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import aligned_cache as cache, kodoku_key as kd, prepare_pitch as prep
from utvocal.dsp import SR
from utvocal.joint import pjs
from utvocal.provenance import sha256


def selected(grid, f0):
    if f0.ndim != 2 or f0.shape[1] != 2 or grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError("Expected two pitch readings and score-note boundaries")
    t = np.arange(len(f0))*prep.STEP+prep.WINDOW//2
    idx, on = prep.coordinates(grid, t)
    use = (on & (t-grid[idx, 0] >= .080*SR) & (grid[idx, 1]-t >= .080*SR)
           & (abs(f0[:, 0]-f0[:, 1]) <= 35.))
    pitch = f0.mean(1)
    delta = pitch-(grid[idx, 2]-69)*100.
    if not use.any():
        raise ValueError("No stable pitch observations")
    offset = float(np.median(delta[use]))
    shift = round(offset/1200)
    if abs(shift) > 1 or abs(offset-1200*shift) > 100:
        raise ValueError("Unsupported score-key discrepancy")
    stable = use & (abs(delta-1200*shift) <= 100)
    spans = [np.flatnonzero(stable & (idx == i)) for i in np.unique(idx[stable])]
    chosen = [x[len(x)//2] for x in spans]
    summary = dict(total=int(on.sum()), windows=int(use.sum()), median=offset, offset=shift,
                   near=int(stable.sum()), selected=len(chosen))
    return t[chosen]/SR, 440*np.exp2(pitch[chosen]/1200.), summary


def proof(audio, time, frequency):
    # The first test treats the measured F0 as fundamental, the second as
    # its own second harmonic. Positions and amplitudes are never optimized.
    return dict(measured=kd.evidence(audio, time, frequency, SR),
                half=kd.evidence(audio, time, frequency*.5, SR))


def compare(path, raw):
    rows = {x.key:x for x in cache.read(path/"pjs", "pjs", "valid")}
    data = {}
    for recording in pjs.load(raw):
        if recording.split != "valid":
            continue
        x = rows[recording.key]
        if (x.source != recording.source or x.notes != recording.notes or x.clock != "written"
                or x.samples != len(recording.audio) or recording.rate != SR):
            raise ValueError("Use the original score and recording")
        grid = np.array([(n.start, n.stop, n.midi) for n in x.notes])
        t, hz, numbers = selected(grid, x.f0)
        data[x.key] = dict(key=x.key, **numbers, **proof(recording.audio, t, hz))
    if data.keys() != rows.keys():
        raise ValueError("Validation song inventory changed")
    return dict(credit=pjs.CREDIT, split="valid", songs=list(data.values()), archive=pjs.SHA,
                inputs=sha256(path/"pjs/index.json"), script=sha256(Path(__file__)),
                spectral_test=sha256(Path(kd.__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pjs", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    if (a.out.exists() or a.out.suffix.lower() != ".json"
            or any(a.out.resolve().is_relative_to(p.resolve()) for p in (a.data, a.pjs))):
        parser.error("Use a fresh report outside the source directories")
    results = compare(a.data, a.pjs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    for s in results["songs"]:
        print(s["key"], round(s["median"]), s["near"], s["selected"], s["measured"]["clear"], s["half"]["clear"])
