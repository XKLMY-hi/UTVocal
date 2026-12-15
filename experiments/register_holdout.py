"""Mask a complete pitch layer and reconstruct its vowels from other recorded notes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import lem_probe as lem
from experiments.check_pitch import track
from experiments.numeric_audit import descriptor, pitch_stats
from utvocal import analysis_v2 as ac
from utvocal.runtime_v2 import V2Codec


def weights(midi, target, mode):
    """Reference selection by pitch only. Mask the target before selecting any donor."""
    notes = np.asarray(midi)
    if len(notes) < 2 or not np.all(np.diff(notes) > 0) or not 0 <= target < len(notes):
        raise ValueError("Use distinct, ascending note numbers")
    delta = notes-notes[target]
    keep = delta != 0
    nearest = int(np.argmin(np.where(keep, abs(delta), np.inf)))
    w = np.zeros(len(notes))
    if mode == "nearest" or mode == "bracket" and target in (0,len(notes)-1):
        w[nearest] = 1.
    elif mode == "bracket":
        span = notes[target+1]-notes[target-1]
        w[target-1], w[target+1] = delta[target+1]/span, -delta[target-1]/span
    elif mode == "mean":
        w[keep] = 1.
    elif mode == "kernel":
        w[keep] = np.exp(-.5*(delta[keep]/5.)**2)
    else:
        raise ValueError(mode)
    return nearest, w/w.sum()


def pool(params, mode):
    """Each row of output uses only the OTHER six notes of the same vowel and register."""
    donors, mixed = [], []
    for t in range(len(lem.NOTES)):
        k, w = weights(lem.MIDI, t, mode)
        donors.append(k)
        selected = np.flatnonzero(w)
        coeff = torch.tensor(w[selected], dtype=params.dtype, device=params.device)
        z = torch.index_select(params, 0, torch.tensor(selected, device=params.device))[:, :, ac.ENV]
        env = (z*coeff[:,None,None]).sum(0)
        p = params[k].clone()
        p[:,ac.ENV] = env-env.amax(-1, keepdim=True)
        mixed.append(p)
    return torch.stack(mixed), torch.tensor(donors, device=params.device)


@torch.inference_mode()
def infer(waves, codec):
    model = codec.model
    p = torch.tensor(np.stack([ac.analyze(x,version=codec.analysis) for x in waves]), device=codec.device)
    samples = torch.tensor(waves, device=codec.device)
    z = model.encode(samples, p)
    q = model.carrier.quadrature(model.carrier.analyze_phase(samples, p))
    noise = torch.randn((1, samples.shape[1]), generator=torch.Generator(device=codec.device).manual_seed(421),
                        device=codec.device).expand_as(samples)
    target = torch.tensor(lem.MIDI, dtype=torch.float32, device=codec.device)
    target = ((target-69)*100)[:,None,None].expand_as(p[..., :1])
    waves_out = {}
    for name in ("nearest","bracket","mean","kernel","oracle"):
        if name == "oracle":
            params, codes, quadrature = p, z, q
        else:
            params, donors = pool(p, name)
            codes = z.index_select(0, donors)
            quadrature = None if q is None else q.index_select(0, donors)
        y = model.decode(codes, params, noise, target, quadrature=quadrature)
        waves_out[name] = y.cpu().numpy()
    return waves_out


def evaluate(data, codec):
    refs = np.stack([[[np.median([descriptor(x) for x in data["ref", c, v, j]], 0)
                       for v in range(5)] for c in range(3)] for j in range(7)])
    records = []
    for color in range(3):
        for vowel in range(5):
            for repeat in range(6):
                waves = np.stack([data["query", color, vowel, j][repeat] for j in range(7)])
                generated = infer(waves, codec)
                for j, note in enumerate(lem.NOTES):
                    truth = descriptor(waves[j])
                    values = {}
                    for key, result in generated.items():
                        y = result[j]
                        vec = descriptor(y)
                        predicted_v = lem.classify([vec], refs[j,color])[0]
                        predicted_c = lem.classify([vec], refs[j,:,vowel])[0]
                        measured = track(y, max_hz=1200)
                        hz = 440*2**((lem.MIDI[j]-69)/12)
                        values[key] = dict(vowel_hit=bool(predicted_v == vowel), color_hit=bool(predicted_c == color),
                                           error_db=float(np.mean(abs(vec-truth))), **pitch_stats(measured, hz))
                    records.append(dict(color=lem.COLORS[color], vowel=lem.VOWELS[vowel], repeat=repeat,
                                        target_note=note, edge=j in (0,6), systems=values))
            print(lem.COLORS[color], lem.VOWELS[vowel], len(records), flush=True)
    return records


def summarize(rows):
    result = {}
    for branch in rows[0]["systems"]:
        def reduce(members):
            data = [r["systems"][branch] for r in members]
            delta = np.array([item["error_db"]-row["systems"]["nearest"]["error_db"]
                              for item,row in zip(data, members)])
            counts = Counter()
            for item in data:
                counts.update({k:int(item[k]) for k in ("vowel_hit", "color_hit", "frames", "within_50")})
            return dict(units=len(data), **counts, median_db=float(np.median([r["error_db"] for r in data])),
                        paired_mean_db=float(delta.mean()), improved=int((delta < -1e-4).sum()),
                        regressed=int((delta > 1e-4).sum()))
        result[branch] = dict(all=reduce(rows), interior=reduce([r for r in rows if not r["edge"]]),
                              edge=reduce([r for r in rows if r["edge"]]),
                              notes={n:reduce([r for r in rows if r["target_note"]==n]) for n in lem.NOTES})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path("data/raw/lem/train.parquet"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.parquet.parent.resolve()):
        parser.error("Choose a new report outside the source directory")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    windows = lem.inputs(args.parquet, all_refs=True, resampler=codec.resampler)
    rows = evaluate(windows, codec)
    report = dict(credit="wik_wav, CC BY 4.0. Japanese vowels resampled, withheld and scored.",
                  url=lem.SOURCE, revision=lem.REV, parquet_sha256=lem.SHA, checkpoint=codec.checkpoint,
                  common_resampler=codec.resampler,
                  device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                  summary=summarize(rows), cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    for k, summary in report["summary"].items():
        print(k, summary["all"])
