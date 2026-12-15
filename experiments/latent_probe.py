"""Cross-fitted linear diagnostics. Only fit readouts, never change the codec."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.factorial_pitch import fixture, PEAKS, TILTS, SEEDS, F0
from experiments.numeric_audit import descriptor
from experiments.vowel_probe import CONTEXTS, templates, stats_at_center
from utvocal.dsp import HOP
from utvocal.inference import LocalCodec, load_audio
from utvocal.provenance import sha256
from utvocal.voicebank import scan, resolve_entry


def cross_fit(x, y, groups, alpha=.1):
    """Each row is predicted once. Means, scales, coefficients use other groups only."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    if len(np.unique(groups)) < 2:
        raise ValueError("Need at least two groups")
    pred, null = np.empty_like(y), np.empty_like(y)
    for group in np.unique(groups):
        test = groups == group
        train = ~test
        centered = (x-x[train].mean(0)) / np.maximum(x[train].std(0), 1e-6)
        z = centered[train]
        mu = y[train].mean(0)
        gram = z.T@z/len(z) + np.eye(z.shape[1])*alpha
        coeff = np.linalg.solve(gram, z.T@(y[train]-mu)/len(z))
        null[test] = mu
        pred[test] = mu+centered[test]@coeff
    return pred, null


def codes(packet, start):
    a = stats_at_center(packet.frames[:, 3:19], start, packet.samples, HOP)
    z = stats_at_center(packet.z, start, packet.samples, HOP*4)
    return dict(A=a, Z=z, AZ=np.r_[a,z])


def evaluate(rows, name, groups, *, layers=None):
    truth = np.array([r[name] for r in rows])
    result = {}
    for code in ("A", "Z", "AZ"):
        x = [r["codes"][code] for r in rows]
        pred, null = cross_fit(x, truth, groups)
        err = pred-truth
        stats = dict(mae=float(abs(err).mean()), null_mae=float(abs(null-truth).mean()),
                     predictive_r2=float(1-(err**2).sum()/((null-truth)**2).sum()))
        if layers:
            hits = {}
            for layer in layers:
                select = [i for i,r in enumerate(rows) if r["layer"] == layer]
                by_context = {ctx:[pred[i] for i in select if rows[i]["ctx"] == ctx]
                              for ctx in CONTEXTS}
                hits[layer] = sum(int(np.sum(np.array(g["margin"]) > 0))
                                  for g in templates(by_context).values())
            stats.update(correct=sum(hits.values()), by_layer=hits)
        result[code] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Expected a new path outside the voicebank")
    torch.set_num_threads(4)
    report = json.loads(args.report.read_text(encoding="utf8"))
    codec = LocalCodec(args.base, report["device"])
    if codec.checkpoint != report["profile"]["base_sha256"]:
        raise ValueError("Wrong checkpoint")
    layers = report["profile"]["layers_midi"]
    bank = scan(args.bank)
    rows = []
    for record in report["records"]:
        src = record["source"]
        entry = resolve_entry(bank, src["alias"])
        path = args.bank/entry["wav"]
        if sha256(path) != src["file_sha256"]:
            raise ValueError("Source mismatch")
        raw = load_audio(path, start=src["start"], stop=src["stop"])
        rows.append(dict(layer=record["layer"], ctx=record["ctx"],
                         target=descriptor(raw[src["pre"]:]), codes=codes(codec.encode(raw), src["pre"])))
    real = evaluate(rows, "target", [r["layer"] for r in rows], layers=layers)
    print("real", real, flush=True)
    synthetic = []
    for shape, peaks in enumerate(PEAKS):
        for tilt in TILTS:
            for seed in SEEDS:
                for f0 in F0:
                    signal = fixture(f0, peaks, tilt, seed)
                    synthetic.append(dict(shape=shape, cents=1200*np.log2(f0/440), tilt=tilt,
                                          codes=codes(codec.encode(signal), 0)))
    groups = [r["shape"] for r in synthetic]
    result = dict(real_envelope=real, synthetic_pitch=evaluate(synthetic, "cents", groups),
                  synthetic_tilt=evaluate(synthetic, "tilt", groups), report=sha256(args.report))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(result["synthetic_pitch"], result["synthetic_tilt"])


if __name__ == "__main__":
    main()
