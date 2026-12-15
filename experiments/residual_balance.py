"""Test residual energy correction, without editing the frozen neural weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.compare_codec import probes
from experiments.material_audit import fixtures, recordings, texture
from utvocal.analysis_v2 import BANDS, LIMITS, PITCH
from utvocal.dsp import FFT
from utvocal.runtime_v2 import V2Codec


def balance(model, residual, params, count=1):
    # Project the actually synthesized residual back to its target band energies.
    # Match pre-carrier energy only. Never lock a transposed vowel to source harmonics.
    onehot = torch.nn.functional.one_hot(model.index, len(LIMITS)-1).to(dtype=torch.float32)
    mask = model.support(params).square()@onehot/onehot.sum(0)
    target = torch.exp(params[..., BANDS]*10)*mask*(FFT*3/16)
    onehot[[0, -1]] *= .5
    floor = 1e-9+.001*target.mean(1, keepdim=True)
    for _ in range(count):
        current = model.spectrum(model.synthesize(residual)).abs().square()@onehot
        gain = ((target+floor)/(current+floor)).clamp(.25, 4.).pow(.425)
        residual = residual*gain.index_select(-1, model.index)
    return residual


def signals(archive, ojama):
    yield from fixtures()
    if archive:
        yield from recordings(archive)
    if ojama:
        for name, wave in probes(ojama):
            if name != "metal":
                yield dict(family="ojama", probe=name), wave


@torch.inference_mode()
def evaluate(codecs, archive, ojama, candidate=balance):
    rows = []
    for row, wave in signals(archive, ojama):
        codec = codecs["auto" if row["family"] == "ojama" else "material"]
        model = codec.model
        p, z = codec.tensors(codec.encode(wave))
        raw = codec.residual(p, z)
        target = p[..., PITCH:PITCH+1]
        systems = {}
        for j in (0, 1, 2):
            spec = candidate(model, raw, p, j)
            y = model.render(spec, p, target)[0, :len(wave)].cpu().numpy()
            systems[str(j)] = texture(wave, y)
        rows.append(dict(**row, systems=systems))
    groups = defaultdict(list)
    for row in rows:
        k = "utau" if "aliases" in row else row["family"]
        groups[k].append(row["systems"])
    summary = {}
    for k, systems in groups.items():
        result = {}
        for j in systems[0]:
            arm = [r[j] for r in systems]
            result[j] = {field:float(np.median([r[field] for r in arm if r[field] is not None]))
                         for field in arm[0] if any(r[field] is not None for r in arm)}
            result[j]["peaks_over_one"] = sum(r["peak"] > 1 for r in arm)
        summary[k] = result
    return dict(checkpoint=codecs["auto"].checkpoint, device=str(codecs["auto"].device),
                summary=summary, records=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--ojama", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report file")
    torch.set_num_threads(2)
    codecs = {m:V2Codec(args.checkpoint, args.device, mode=m) for m in ("auto","material")}
    info = evaluate(codecs, args.archive, args.ojama)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
    fields = ["spectral_convergence", "contour_l1", "shape_tv", "4_10_mae_db", "10_16_mae_db",
              "16_24_mae_db", "snr_db", "peaks_over_one"]
    print(*fields)
    for k, systems in info["summary"].items():
        for count, scores in systems.items():
            print(k, count, *[round(scores.get(field, -1000), 4) for field in fields])
