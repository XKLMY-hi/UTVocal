"""Can a held-out pitch or vowel be read from each code on a frozen model?

This is a diagnostic linear fit. It never updates the codec. Each feature vector
represents a distinct complete recording or analytic condition. Keep all six
vowel positions of one Japanese utterance together. Save metrics only.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import lem_probe as lem
from experiments.factorial_pitch import F0, PEAKS, SEEDS, TILTS, fixture
from experiments.latent_probe import cross_fit
from utvocal import analysis_v2 as ac
from utvocal.runtime_v2 import V2Codec


def pool(x):
    # Aggregate the middle 120 ms, avoiding cut edges. A recording is one observation.
    start = x.size(1)//4
    y = x[:, start:3*start].reshape(-1, x.size(-1)).cpu().double().numpy()
    return np.concatenate((y.mean(0), y.std(0)))


@torch.inference_mode()
def representations(codec, waves):
    model = codec.model
    p = torch.tensor(np.stack([ac.analyze(x,version=codec.analysis) for x in waves]), device=codec.device)
    s = model.spectrum(torch.as_tensor(waves, device=codec.device))
    z = model.encode_spectrum(s, p)
    # Separate the acoustic side input to the encoder from its masked signal path.
    # These two interventions are intentionally not used for synthesis.
    sil = model.encode_spectrum(torch.zeros_like(s), p)
    n = s*model.support(p)/model.amplitude(p).clamp_min(1e-6)
    f = torch.cat((n.real, n.imag), -1).clamp(-12, 12)
    h = model.analysis(torch.cat((f, torch.zeros_like(p[..., :ac.PITCH])), -1))
    count = h.size(1)//4*model.config.tokens_per_block
    only = model.pack(h.reshape(len(h), count, -1)).reshape_as(z)
    # Suppress pitch-dependent nearest-partial extrapolation below 500 Hz.
    # Keep only a pooled central-band descriptor for this diagnostic, never
    # discard those frequencies in the render path.
    shape = p[..., ac.ENV][..., 3:27]
    shape = shape-shape.mean(-1, keepdim=True)
    center = shape[:,12:36].reshape(-1, shape.size(-1)).mean(0).cpu().double().numpy()
    envelope = pool(p[..., ac.ENV])
    return dict(explicit=pool(p[..., ac.PITCH:ac.PITCH+1]), envelope=envelope,
                envelope_mean=envelope[:len(ac.KNOTS)], envelope_middle=center,
                controls=pool(p[..., :ac.PITCH]),
                Z=pool(z), Z_control_only=pool(sil), Z_masked_only=pool(only))


def permuted(values, strata, rng):
    """Permute whole recordings within matched non-target factors."""
    shuffled = values.copy()
    for group in sorted(set(strata)):
        rows = [i for i, k in enumerate(strata) if k == group]
        shuffled[rows] = values[rng.permutation(rows)]
    return shuffled


def readout(records, name, folds, *, classes=None, alpha=.1, permutations=99):
    """Cross-fit regression/classification by level of an orthogonal factor.

    Predictions from label shuffles share the same fold-specific transforms
    and regularization. Reuse one solve for all columns of outcomes.
    """
    values = np.asarray([r[name] for r in records])
    if classes:
        values = np.eye(classes)[values.astype(int)]
    else:
        values = values.astype(float)[:, None]
    groups = [r[folds] for r in records]
    factors = sorted(set(records[0])-{"features",name})
    strata = [tuple(row[k] for k in factors) for row in records]
    if any(sum(item == key for item in strata) < 2 for key in strata):
        raise ValueError("Incomplete factor cross")
    rng = np.random.default_rng(146)
    truth = np.stack([values]+[permuted(values, strata, rng) for _ in range(permutations)], 1)
    label = truth.reshape(len(records), -1)
    info = dict(observations=len(records), target=name, held_out=folds, groups=len(set(groups)),
                permutations=permutations, classes=classes, alpha=alpha, results={})
    for key in records[0]["features"]:
        x = [r["features"][key] for r in records]
        pred, null = cross_fit(x, label, groups, alpha=alpha)
        err = (pred-label).reshape(truth.shape)
        ref = (null-label).reshape(truth.shape)
        r2 = 1-(err**2).sum((0,2))/(ref**2).sum((0,2))
        result = dict(r2=float(r2[0]), shuffled_p95_r2=float(np.percentile(r2[1:], 95)),
                      p_permutation=float((1+(r2[1:]>=r2[0]).sum())/len(r2)))
        if classes:
            aligned = pred.reshape(truth.shape)[:,0,:]
            chosen = aligned.argmax(-1)
            ties = np.sum(aligned==aligned.max(-1, keepdims=True), axis=-1)>1
            result.update(correct=int(((chosen == values.argmax(-1)) & ~ties).sum()), ties=int(ties.sum()))
        else:
            result.update(mae=float(abs(err[:,0]).mean()), null_mae=float(abs(ref[:,0]).mean()))
        info["results"][key] = result
    return info


def analytic(codec):
    records = []
    for index, peaks in enumerate(PEAKS):
        for tilt in TILTS:
            for seed in SEEDS:
                for f0 in F0:
                    wave = fixture(f0, peaks, tilt, seed)
                    records.append(dict(pitch=1200*np.log2(f0/440), tilt=tilt, seed=seed, shape=index,
                                        features=representations(codec, wave[None])))
    return dict(pitch=readout(records, "pitch", "shape"), tilt=readout(records, "tilt", "shape"),
                shape=readout(records, "shape", "pitch", classes=5))


def recorded(codec, data):
    records = []
    for (kind, color, vowel, note), waves in sorted(data.items()):
        if kind == "query":
            records.append(dict(pitch=100*(lem.MIDI[note]-69), color=color, vowel=vowel,
                                features=representations(codec, waves)))
    if len(records) != 105:
        raise ValueError("Expected the full 3 x 5 x 7 panel")
    return dict(pitch=readout(records, "pitch", "vowel"), color=readout(records, "color", "pitch", classes=3),
                vowel=readout(records, "vowel", "pitch", classes=5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, nargs="+")
    parser.add_argument("--parquet", type=Path, help="Optional original CC BY 4.0 Japanese panel")
    parser.add_argument("--device", choices=("cuda","cpu"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.parquet and args.out.resolve().is_relative_to(args.parquet.parent.resolve()):
        parser.error("Choose a new report path outside the source folder")
    torch.set_num_threads(2)
    report = dict(device=args.device, torch=str(torch.__version__), numpy=np.__version__, models={})
    data = None
    for path in args.checkpoint:
        codec = V2Codec(path, args.device)
        if codec.checkpoint in report["models"]:
            parser.error("Duplicate checkpoint")
        result = dict(analytic=analytic(codec))
        if args.parquet:
            if data is None:
                data = lem.inputs(args.parquet, resampler=codec.resampler)
                report["recordings"] = dict(credit="wik_wav, CC BY 4.0, resampled and analyzed vowels",
                    url=lem.SOURCE, revision=lem.REV, sha256=lem.SHA, resampler=codec.resampler)
            elif report["recordings"]["resampler"] != codec.resampler:
                parser.error("Use the same resampler in each comparison")
            result["recorded"] = recorded(codec, data)
        report["models"][codec.checkpoint] = dict(step=codec.step,
            model=codec.provenance["recipe"]["model"], panels=result)
        print(path, codec.step)
        for name, panel in result.items():
            for target, info in panel.items():
                print(name, target, "cross-fitted R2", {k:round(v["r2"], 3) for k,v in info["results"].items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
