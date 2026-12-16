"""Estimate stochastic texture on paired clear/extreme vowels. No waveform output."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import extreme_paired as db, voice_qualities as vq
from experiments.check_pitch import track
from utvocal import texture
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256


SEEDS = (1471, 4127, 8314)
LEVELS = (.25, .4, .55, .7, .85)
SOURCE = texture.Texture(np.zeros(texture.COUNT), np.ones(texture.COUNT))


def shape(x):
    """Independent test representation at 80 ms, with nonoverlapping log bands."""
    if x.ndim != 2 or x.shape[1] != vq.CLIP:
        raise ValueError("Expected complete 320 ms vowel observations")
    frames = x[:, vq.WINDOW//2:-vq.WINDOW//2].reshape(len(x), 3, vq.WINDOW)
    spectrum = np.fft.rfft(frames*np.hanning(vq.WINDOW), n=8192)
    power = np.mean(abs(spectrum)**2, axis=1)
    edges = np.searchsorted(vq.FREQ, 80.*np.exp2(np.arange(24)/3.))
    bands = np.add.reduceat(power[:, :edges[-1]], edges[:-1], axis=1)
    dbs = 10*np.log10(bands+bands.mean(1, keepdims=True)*1.e-9+1.e-15)
    return dbs-dbs.mean(1, keepdims=True)


def reference_groups(keys):
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated evaluation condition")
    speakers = sorted({s for s, _, _ in keys})
    if len(speakers) < 2 or len(keys) != len(speakers)*6:
        raise ValueError("Need six conditions for every evaluation performer")
    vowel, identity = [], []
    for s, reg, v in keys:
        vowel.append([keys.index((s, reg, c)) for c in "aiu" if v != c])
        identity.append([keys.index((c, reg, v)) for c in speakers if s != c])
    return np.array(vowel), np.array(identity)


def distances(prediction, target, groups):
    dist = abs(prediction[:, None]-target[None]).mean(-1)
    own = np.diag(dist)[:, None]
    v, s = [np.take_along_axis(dist, q, axis=1) for q in groups]
    return dict(mae_db=own[:, 0], vowel=(own < v).all(1).astype(float),
                identity=(own < s).mean(1), top1=(own < s).all(1).astype(float))


def panel(x):
    return np.asarray([[r.values[name] for name in vq.BASIC] for r in map(vq.analyze, x)])


def pitch(w):
    return np.stack([track(x, max_hz=1200.) for x in w])


def pitch_result(hz, base):
    ok = np.isfinite(base)
    cents = np.abs(1200.*np.log2(hz/base))
    return dict(frames=ok.sum(1), tracked=(ok & np.isfinite(hz)).sum(1),
                followed=(cents <= 50.).sum(1), octaves=(abs(cents-1200.) <= 50.).sum(1))


class Compare:
    def __init__(self, keys, waves):
        self.keys = keys
        self.groups = reference_groups(keys)
        self.voice = shape(waves[:, 0])
        self.target = shape(waves[:, 1])
        self.a = panel(waves[:, 0])
        self.b = panel(waves[:, 1])
        self.base = pitch(waves[:, 0])

    def score(self, x):
        actual = panel(x)
        desc = shape(x)
        output = distances(desc, self.target, self.groups)
        output.update({"clear_"+k:y for k, y in distances(desc, self.voice, self.groups).items()})
        output.update(pitch_result(pitch(x), self.base))
        for i, name in enumerate(vq.BASIC):
            output["actual_"+name] = actual[:, i]
            output["error_"+name] = abs(actual[:, i]-self.b[:, i])
        output["peak"] = abs(x).max(1)
        return output

    def summarize(self, observations):
        means = {k:np.stack([o[k] for o in observations]).mean(0) for k in observations[0]}
        people = np.array([key[0] for key in self.keys])
        result = {}
        for name, indices in [("overall", np.ones(len(people), bool)),
                              *((str(s), people == s) for s in np.unique(people))]:
            row = {k:float(vals[indices].mean()) for k, vals in means.items()}
            for k in ("frames", "tracked", "followed", "octaves"):
                row[k] = int(sum(q[k][indices].sum() for q in observations))
            row["pitch_rate"] = row["followed"]/max(1, row["frames"])
            row["max_peak"] = float(max(q["peak"][indices].max() for q in observations))
            result[name] = row
        return result


def train(data):
    keys, waves, meta = db.load(data, "train")
    if any(db.partition(k[0]) != "train" for k in keys):
        raise ValueError("Unexpected training performers")
    a, b = [SOURCE.descriptors(torch.tensor(waves[:, i])).numpy() for i in (0, 1)]
    return {m:texture.fit(a, b, m) for m in texture.TREATMENTS}, meta


def provenance(meta):
    return dict(archive=meta["archive"], training=meta["signals"], credit=meta["credit"],
                version=meta["version"], model=sha256(Path(texture.__file__)), metric=sha256(Path(vq.__file__)),
                training_code=sha256(Path(__file__)))


def evaluate(model, waves, compare):
    out = {}
    dry = torch.tensor(waves[:, 0])
    n = vq.CLIP//HOP
    for level in LEVELS:
        amount = torch.full((len(dry), n), level)
        entries = [compare.score(model(dry, amount, seed=seed).numpy()) for seed in SEEDS]
        out[str(level)] = compare.summarize(entries)
    return out


def run(a):
    if a.frozen:
        _, _, meta = db.load(a.data, "train")
        models = {}
        for p in a.frozen:
            model, proof = texture.Texture.load(p)
            name = proof["method"]+"_"+model.excitation
            if {k:proof[k] for k in provenance(meta)} != provenance(meta) or name in models:
                raise ValueError("Prior, source or evaluation code changed, or repeated method")
            models[name] = model, sha256(p)
        split = "test"
    else:
        parameters, meta = train(a.data)
        split = "valid"
    keys, waves, est = db.load(a.data, split)
    if {r["singer"] for r in meta["records"]} & {s for s, _, _ in keys}:
        raise ValueError("A training singer is also used for evaluation")
    a.out.mkdir(parents=True)
    if not a.frozen:
        models = {}
        for method, (bias, gain) in parameters.items():
            for excitation in texture.EXCITATIONS:
                tag = method+"_"+excitation
                model = texture.Texture(bias, gain, excitation=excitation)
                path = a.out/(tag+".json")
                model.save(path, dict(**provenance(meta), method=method))
                restored, _ = texture.Texture.load(path)
                models[tag] = restored, sha256(path)
    info = dict(provenance=provenance(meta), evaluation=est["signals"], split=split,
                sizes=db.SIZES, seeds=SEEDS, weights={k:v[1] for k, v in models.items()})
    compare = Compare(keys, waves)
    info["dry"] = compare.summarize([compare.score(waves[:, 0])])
    info["natural"] = compare.summarize([compare.score(waves[:, 1])])
    info["results"] = {}
    for method, (model, _) in models.items():
        stats = evaluate(model, waves, compare)
        print(method, [round(z["overall"]["mae_db"], 3) for z in stats.values()],
              [round(z["overall"]["pitch_rate"], 3) for z in stats.values()], flush=True)
        info["results"][method] = stats
    with (a.out/"report.json").open("x", encoding="utf8") as f:
        json.dump(info, f, allow_nan=False, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", nargs="+", type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        parser.error("Choose a fresh directory outside the source panel")
    torch.set_num_threads(1)
    run(args)
