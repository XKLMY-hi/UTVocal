"""Separate singer offsets from the shared change of spectra across pitch.

Only the 13 training singers in the verified VocalSet vowel study fit the
field. Eliminate each singer's nuisance curve before pooling normal equations.
Keep both a harmonic-observation and a plain spectral baseline.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import frequency_data as fd, singer_data as ds
from utvocal.joint import tract as tr
from utvocal.joint.tract import N, K, B
from utvocal.provenance import sha256


def eliminate(notes, values, *, harmonic, ridge=.55):
    """Schur complement of the nuisance spectrum for one singer, one vowel."""
    p = np.asarray(notes)
    y = np.asarray(values)
    if (p.ndim != 1 or y.shape != (len(p), N) or not np.isfinite(y).all() or not len(p)
            or ridge <= 0):
        raise ValueError("Expected paired spectra and registers")
    projection = tr.operator(p, harmonic=harmonic)
    base = (projection[:, :, None, :]*tr.design(p)[:, None, :, None]).reshape(-1, B*N)
    bias = projection.reshape(-1, N)
    # Avoid giving a wider register range more influence at every pitch.
    # Roughly 15 observed register cells per singer/vowel across both tasks.
    w = 15./len(p)
    d2 = np.diff(np.eye(N), n=2, axis=0)
    cross = w*base.T@bias
    nuisance = w*bias.T@bias + ridge*(np.eye(N)+.22*d2.T@d2)
    lhs = w*base.T-cross@np.linalg.solve(nuisance, w*bias.T)
    return lhs@base, lhs@y.ravel()


def contributions(training, *, harmonic):
    if (len(training) < 3 or not set(training).issubset(ds.allowed("train"))
            or any(k != g.name for k, groups in training.items() for g in groups)):
        raise ValueError("Use only training singers")
    result = {}
    for name, pair in training.items():
        p = np.vstack([g.pitch for g in pair])
        y = np.vstack([g.env for g in pair])
        present = np.vstack([g.count for g in pair]) > 0
        result[name] = [eliminate(p[use, v], y[use, v], harmonic=harmonic)
                        for v, use in enumerate(present.T)]
    return result


def estimate(blocks, *, leave=None):
    names = sorted(set(blocks)-{leave})
    if len(names) < 2:
        raise ValueError("Need multiple singers for the common trend")
    freq = np.kron(np.eye(B), np.diff(np.eye(N), n=2, axis=0))
    note = np.kron(np.diff(np.eye(B), n=2, axis=0), np.eye(N))
    regular = .15*freq.T@freq+.28*note.T@note+.004*np.eye(B*N)
    result = []
    for v in range(K):
        lhs = sum(blocks[k][v][0] for k in names)+regular
        rhs = sum(blocks[k][v][1] for k in names)
        result.append(tr.zero_gain(np.linalg.solve(lhs, rhs).reshape(B, N)))
    return np.stack(result)


def proof(path):
    data = ds.read(path)
    if data["partitions"] != ["train", "valid"]:
        raise ValueError("Need the development partition")
    return dict(training_singers=sorted(ds.allowed("train")), credit=data["credit"],
                panel=sha256(path), code={m.__name__:sha256(Path(m.__file__)) for m in (ds, fd, tr)},
                trainer=sha256(Path(__file__)),
                changes="Fit common register curves from stable ordinary vowels. No artist-specific vectors.")


def write(path, out, prior):
    provenance = proof(path)
    panel = fd.read_vocal(path, "train")
    out.mkdir(parents=True, exist_ok=False)
    for name, harmonic in (("plain", False), ("harmonic", True)):
        blocks = contributions(panel, harmonic=harmonic)
        model = tr.Field(estimate(blocks), prior, harmonic=harmonic)
        model.save(out/(name+".json"), provenance)
    print(json.dumps(dict(voices=len(panel), prior=vars(prior),
                          labels=sum(int(g.count.sum()) for pair in panel.values() for g in pair))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    for key, value in vars(tr.Prior()).items():
        ap.add_argument("--"+key, type=float, default=value)
    args = ap.parse_args()
    write(args.data, args.out, tr.Prior(**{k:getattr(args, k) for k in vars(tr.Prior())}))
