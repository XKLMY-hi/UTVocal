"""Local, non-commercial channel sensitivity audit. No optimization or exported features.

The Hannover archive groups simultaneous recordings. Prompted mode is a
stratification label, not a physiological measurement or a listener rating.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from utvocal import analysis_v2 as ac, resampling
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256
from utvocal.timbre import centered


CREDIT = dict(title="A Dataset for Automatic Vocal Mode Classification", version="v2",
              authors=["Reemt Hinrichs", "Sonja Stephan", "Alexander Lange", "Jörn Ostermann"],
              venue="EvoMUSART 2026", license="CC BY-NC 4.0",
              license_url="https://creativecommons.org/licenses/by-nc/4.0/",
              url="https://zenodo.org/records/14276415",
              changes="Centered excerpts, resampling, normalization, spectral and pitch statistics only")
HASH = "2dc91cfdbf4b2526c47dc3c7b43b58bc83f035074642f8332c2d7ec0abcd8576"
DEVICES = ("Behringer", "Messmikrofon", "MotorolaOne", "IPhone")
BASE = DEVICES[0]
CONDITIONS = ("singer", "prompt", "vowel")
METHODS = ("absolute", "detrend", "local")
DB = 100/np.log(10)


@dataclass(frozen=True)
class Snapshot:
    pitch: float
    stable: bool
    shape: np.ndarray


def catalogue(z):
    result = defaultdict(dict)
    for p in z.namelist():
        if not p.endswith(".wav") or p.startswith("ExcludedSamples/"):
            continue
        device, mode_dir, file = p.split("/")
        subject, mode, vowel, note, source, rep = file[:-4].split("_")
        key = (subject, mode, vowel, note, rep)
        if (device not in DEVICES or source.lower() != device.lower() or mode != mode_dir.lower()
                or subject not in ("s1", "s2", "s3", "s4") or device in result[key]):
            raise ValueError("Unexpected or repeated recording")
        result[key][device] = p
    if (len(result) != 3752 or any(not {BASE, DEVICES[1]}.issubset(row) for row in result.values())
            or [sum(dev in row for row in result.values()) for dev in DEVICES] != [3752, 3752, 3243, 2588]):
        raise ValueError("Incomplete device inventory")
    return result


def windows(x, rate):
    """An aligned 80 ms measurement at clip center. Normalize before classification."""
    if rate != 44100 or x.ndim != 1 or len(x) < 7056 or not np.isfinite(x).all():
        raise ValueError("Unexpected microphone signal")
    i = (len(x)-7056)//2
    segment = resampling.to_48k(x[i:i+7056], rate)
    segment = segment*(.5/max(1.e-5, float(abs(segment).max())))
    start = (len(segment)-16*HOP+HOP-ac.WINDOW)//2
    return np.lib.stride_tricks.sliding_window_view(segment, ac.WINDOW)[start:start+16*HOP:HOP]


def read(z, files):
    results = defaultdict(dict)
    batch = []
    jobs = []

    def commit():
        if batch:
            p = ac.analyze_frames(np.concatenate(batch), "auto", version=ac.REFINED)
            for (k, d), row in zip(jobs, p.reshape(len(jobs), 16, ac.CHANNELS), strict=True):
                pitch = row[:, ac.PITCH]
                stable = (row[:, ac.STRENGTH].min() >= .85 and np.ptp(pitch) <= 100
                          and row[:, ac.LEVEL].min() >= np.log(.004)/5)
                results[k][d] = Snapshot(float(np.median(pitch)), bool(stable),
                                         centered(row[:, ac.ENV].mean(0))*DB)
            jobs.clear()
            batch.clear()

    lookup = {name:(k, d) for k, record in files.items() for d, name in record.items()}
    # Read in archive order for rotating disks.
    for i, entry in enumerate(z.infolist()):
        if entry.filename not in lookup:
            continue
        audio, rate = sf.read(io.BytesIO(z.read(entry)), dtype="float32")
        batch.append(windows(audio, rate))
        jobs.append(lookup[entry.filename])
        if len(batch) >= 24:
            commit()
        if i % 1024 == 0:
            print(i, "members", flush=True)
    commit()
    if {k:set(s) for k, s in files.items()} != {k:set(s) for k, s in results.items()}:
        raise ValueError("Incomplete measurements")
    return results


def transform(x):
    """Fixed baselines. No microphone, singer or global dataset averages are fitted."""
    f = np.log2(np.asarray(ac.KNOTS))
    f -= f.mean()
    detrended = x-(x@f)[..., None]*f/np.sum(f**2)
    padded = np.pad(x, [(0, 0)]*(x.ndim-1)+[(3, 3)], mode="edge")
    smooth = np.lib.stride_tricks.sliding_window_view(padded, 7, axis=-1)
    local = x-smooth@(np.array([1., 2., 3., 4., 3., 2., 1.])/16.)
    return np.stack((x, detrended, local), axis=-2)


def stats(x):
    vals = np.asarray(x)
    if not len(vals):
        return dict(count=0)
    return dict(count=len(vals), mean=float(np.mean(vals)), median=float(np.median(vals)),
                p95=float(np.quantile(vals, .95)))


def pairing(data, device):
    pairs = [(row[BASE], row[device]) for row in data.values() if device in row]
    stable = [(a, b) for a, b in pairs if a.stable and b.stable]
    difference = np.array([abs(a.pitch-b.pitch) for a, b in stable])
    raw = np.array([abs(a.shape-b.shape).mean() for a, b in stable])
    return dict(pairs=len(pairs), reference_stable=sum(a.stable for a, _ in pairs),
                device_stable=sum(b.stable for _, b in pairs), both_stable=len(stable),
                cents=stats(difference), within_50=int((difference <= 50).sum()),
                octave=int((abs(difference-1200) <= 50).sum()), envelope_db=stats(raw),
                concordant_db=stats(raw[difference <= 50]))


def nominal(note):
    labels = "C C# D D# E F F# G G# A A# B".split()
    return 100*(12*(int(note[0])+1)+labels.index(note[1:])-69)


def octave_pairs(data, device):
    """Classify disagreements by nominal proximity. A prompt is not exact F0."""
    counts = Counter()
    for k, row in data.items():
        if device not in row or not row[BASE].stable or not row[device].stable:
            continue
        a, b = row[BASE].pitch, row[device].pitch
        if abs(abs(a-b)-1200) > 50:
            continue
        ref = nominal(k[3])
        if abs(a-ref) <= 150:
            counts["base_near"] += 1
        elif abs(b-ref) <= 150:
            counts["device_near"] += 1
        else:
            counts["neither"] += 1
        counts["higher" if b > a else "lower"] += 1
    return dict(counts)


def challenges(data, axis, *, tight=False):
    """Choose repeated takes and matched alternatives on the reference mic alone.

    Each query uses an independent same-class production plus one production
    from another class. Match all other nominal attributes including note,
    then require the measured reference pitches to be within 50 cents.
    """
    groups = defaultdict(list)
    for key, row in data.items():
        if row[BASE].stable:
            fixed = key[:axis]+key[axis+1:4]
            groups[fixed].append(key)
    for group in groups.values():
        for query in group:
            pitch = data[query][BASE].pitch
            distance = {k:abs(data[k][BASE].pitch-pitch) for k in group if k != query}
            same = [k for k, diff in distance.items() if k[axis] == query[axis] and diff <= 50]
            other = [k for k, diff in distance.items() if k[axis] != query[axis] and diff <= 50]
            if not same or not other:
                continue
            if tight:
                own, rival = min(((a, b) for a in same for b in other),
                                 key=lambda pair:(abs(distance[pair[0]]-distance[pair[1]]),
                                                  distance[pair[0]]+distance[pair[1]], pair))
                if abs(distance[own]-distance[rival]) > 5:
                    continue
            else:
                own = min(same, key=lambda k:(distance[k], k))
                rival = min(other, key=lambda k:(abs(distance[k]-distance[own]), k))
            yield query, own, rival


def probes(data, axis, *, tight=False):
    tasks = list(challenges(data, axis, tight=tight))
    out = {}
    for dev in DEVICES[1:]:
        eligible = [(q, a, b) for q, a, b in tasks if dev in data[q]]
        if not eligible:
            raise ValueError("Empty channel challenge")
        keys = sorted({k for task in eligible for k in task})
        base = {k:transform(data[k][BASE].shape) for k in keys}
        reference, device, matched, decoy = [], [], [], []
        alive, labels, f0 = [], [], []
        for query, first, second in eligible:
            source = data[query][dev]
            reference.append(base[query])
            device.append(transform(source.shape))
            matched.append(base[first])
            decoy.append(base[second])
            alive.append(source.stable)
            labels.append(query[0])
            f0.append([abs(data[k][BASE].pitch-data[query][BASE].pitch) for k in (first, second)])
        alive = np.array(alive)
        f0 = np.array(f0)
        s = dict(count=len(eligible), stable=int(alive.sum()), subjects=dict(Counter(labels)),
                 pitch_wins=int((f0[:, 0] < f0[:, 1]).sum()),
                 pitch_ties=int((f0[:, 0] == f0[:, 1]).sum()), pitch_distances=f0.mean(0).tolist())
        for name, query in [("within", reference), ("across", device)]:
            a = abs(np.array(query)-np.array(matched)).mean(-1)
            b = abs(np.array(query)-np.array(decoy)).mean(-1)
            valid = alive if name == "across" else np.ones(len(a), bool)
            s[name] = {key:dict(wins=int((valid & (a[:, j] < b[:, j])).sum()),
                                stable_wins=int((alive & (a[:, j] < b[:, j])).sum()),
                                ties=int((valid & (a[:, j] == b[:, j])).sum()),
                                same=stats(a[alive, j]), different=stats(b[alive, j]))
                       for j, key in enumerate(METHODS)}
        out[dev] = s
    return out


def run(path):
    if path.stat().st_size != 1353599392 or sha256(path) != HASH:
        raise ValueError("Expected the pinned Hannover archive")
    with zipfile.ZipFile(path) as z:
        files = catalogue(z)
        measured = read(z, files)
    return dict(archive=HASH, source=CREDIT, takes=len(files), script=sha256(Path(__file__)),
                analysis=sha256(Path(ac.__file__)), resampler=resampling.VERSION, numpy=np.__version__,
                paired={k:pairing(measured, k) for k in DEVICES[1:]},
                octaves={k:octave_pairs(measured, k) for k in DEVICES[1:]},
                tight={name:probes(measured, i, tight=True) for i, name in enumerate(CONDITIONS)},
                challenges={name:probes(measured, i) for i, name in enumerate(CONDITIONS)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json":
        parser.error("Expected a fresh JSON destination")
    result = run(a.archive)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["paired"])
