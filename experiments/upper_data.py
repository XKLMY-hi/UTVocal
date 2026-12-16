"""Derive upper-band periodic energy labels for the training-only residual code crops."""

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import latent_data
from utvocal import analysis_v2 as ac, latent, upper_pitch as upper
from utvocal.pretrain import features, sampling
from utvocal.provenance import sha256


FORMAT = "utvocal.upper_training.v1"


def source_hashes(data, params):
    return dict(corpus=sha256(data/"corpus.json"), features=sha256(params/"features.json"))


def fingerprint():
    return {p.name:sha256(p) for p in (Path(__file__), Path(upper.__file__), Path(ac.__file__),
                                        Path(latent_data.__file__), Path(sampling.__file__))}


def checked_labels(wave, p, condition):
    """Require the same controls including voicing but excluding explicit pitch."""
    if (p.ndim != 2 or p.size(1) != ac.CHANNELS or
            not torch.equal(latent.condition(p[None])[0], condition)):
        raise ValueError("The code crop and the upper-band targets do not match")
    y = upper.analyze(wave.numpy(), p.numpy(), first=upper.FIRST)
    if (y.shape != (len(p), upper.LEGACY_DIM) or not np.isfinite(y).all()
            or np.any(y < 0.) or np.any(y > p[:, ac.STRENGTH:ac.STRENGTH+1].numpy()+1e-6)):
        raise ValueError("Upper power must be bounded by measured periodicity")
    return y


def build(a):
    start = time.perf_counter()
    info, samples = latent_data.load(a.codes, dry=a.dry)
    if any(info[k] != v for k, v in source_hashes(a.data, a.features).items()):
        raise ValueError("Inconsistent input data")
    store = features.load(a.data, a.features, full=not a.dry, version=ac.REFINED)
    train = sampling.Sampler(*store, seed=info["seed"], blocks=info["blocks"], split="train")
    rows = latent_data.crops(train, info["examples"])
    if store[0]["synthetic_only"] != a.dry or latent_data.signature(rows) != info["crops"]:
        raise ValueError("Inconsistent training crops")
    a.out.mkdir(parents=True, exist_ok=False)
    f = a.out/"periodic.f32"
    with f.open("xb") as stream:
        for i in range(0, len(rows), 16):
            x, p = train.tensors(rows[i:i+16], "cpu")
            for j in range(len(x)):
                y = checked_labels(x[j], p[j], samples[i+j, :, :latent.CONDITIONS])
                stream.write(y.astype("<f4", copy=False).tobytes())
            if i%512 == 0:
                print(i, "/", len(rows), round(time.perf_counter()-start, 1), flush=True)
    result = dict(format=FORMAT, dry=a.dry, inputs=sha256(a.codes/"manifest.json"),
                  code=fingerprint(), sha256=sha256(f), first=upper.FIRST, last=upper.LAST,
                  elapsed_s=time.perf_counter()-start, **source_hashes(a.data, a.features))
    with (a.out/"manifest.json").open("x", encoding="utf8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
    return result


def load(codes, path, dry):
    info, samples = latent_data.load(codes, dry=dry)
    labels = json.loads((path/"manifest.json").read_text(encoding="utf8"))
    f = path/"periodic.f32"
    shape = (*samples.shape[:2], upper.LEGACY_DIM)
    if (labels["format"] != FORMAT or labels["dry"] is not dry or labels["code"] != fingerprint()
            or labels["inputs"] != sha256(codes/"manifest.json")
            or labels["first"] != upper.FIRST or labels["last"] != upper.LAST
            or any(labels[k] != info[k] for k in ("corpus", "features"))
            or f.stat().st_size != 4*np.prod(shape) or sha256(f) != labels["sha256"]):
        raise ValueError("Inconsistent upper-band targets")
    y = torch.from_numpy(np.memmap(f, dtype="<f4", mode="c", shape=shape))
    return info, torch.cat((samples[..., :latent.CONDITIONS], y), dim=-1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "codes", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--dry", action="store_true")
    args = p.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(v.resolve())
                                for v in (args.data, args.features, args.codes)):
        p.error("Use a new directory outside the inputs")
    torch.set_num_threads(1)
    print(build(args))
