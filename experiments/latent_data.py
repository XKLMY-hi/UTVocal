"""Build a private, fingerprinted store of training-only V2 controls and residual codes."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal import analysis_v2 as ac, latent
from utvocal.pretrain import corpus, features, sampling
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


FORMAT = "utvocal.training_codes.v1"


def crops(sampler, count):
    """Keep the Japanese score corpus out of the code predictor entirely.

    The codec itself saw NIT recordings. Evaluation on NIT only checks transfer
    through the score path, never generalization to an unseen performer.
    """
    if sampler.split != "train" or count < 1 or not any(not k.startswith("nitech/") for k in sampler.names):
        raise ValueError("Need nonempty, permitted training families")
    chosen = []
    step = 1
    while len(chosen) < count:
        draw = sampler.batch(step, 256)
        chosen.extend(c for c in draw if not sampler.items[c.index]["family"].startswith("nitech/"))
        step += 1
    return sorted(chosen[:count], key=lambda c:c.start)


def signature(rows):
    return hashlib.sha256(json.dumps([asdict(c) for c in rows], sort_keys=True).encode("utf8")).hexdigest()


def load_source(data, params, checkpoint, device, dry):
    codec = V2Codec(checkpoint, device)
    config = codec.model.config
    source = dict(corpus=sha256(data/"corpus.json"), features=sha256(params/"features.json"))
    if (config.tokens_per_block != 4 or config.synthesis != "anchored" or codec.analysis != ac.REFINED
            or any(codec.provenance[k] != value for k, value in source.items())):
        raise ValueError("Expected a matching 200 Hz V2.1 codec and source data")
    store = features.load(data, params, full=not dry, version=codec.analysis)
    if store[0]["synthetic_only"] != dry:
        raise ValueError("Use --dry only on a synthetic store")
    return codec, store, source


@torch.inference_mode()
def build(args):
    start = time.perf_counter()
    codec, store, source = load_source(args.data, args.features, args.checkpoint, args.device, args.dry)
    train = sampling.Sampler(*store, seed=args.seed, blocks=args.blocks, split="train")
    rows = crops(train, args.examples)
    family = Counter(train.items[c.index]["family"] for c in rows)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"train.f32"
    print("encoding", len(rows), "crops from", len(family), "families", flush=True)
    with path.open("xb") as stream:
        for i in range(0, len(rows), args.batch):
            batch = rows[i:i+args.batch]
            x, p = train.tensors(batch, codec.device)
            z = latent.frames(codec.model.encode(x, p))
            values = torch.cat((latent.condition(p), z), dim=-1).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite latent training input")
            stream.write(values.astype("<f4", copy=False).tobytes())
    channels = codec.model.config.latent//4
    data = dict(format=FORMAT, **source, dry=args.dry, codec=codec.checkpoint, step=codec.step,
                batch=args.batch, channels=channels, blocks=args.blocks, examples=len(rows), seed=args.seed,
                crops=signature(rows), families=family, clips=len({c.index for c in rows}),
                torch=str(torch.__version__), device=args.device, credits=store[0]["credits"],
                sha256=sha256(path), elapsed_s=time.perf_counter()-start,
                code={p.name:sha256(p) for p in (Path(__file__), Path(latent.__file__), Path(sampling.__file__))})
    with (args.out/"manifest.json").open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    return data


def load(path, dry=False):
    info = json.loads((path/"manifest.json").read_text(encoding="utf8"))
    if (info.get("format") != FORMAT or info["dry"] is not dry or not info["families"]
            or any(f.startswith("nitech/") or corpus.source_role(f) != "train" for f in info["families"])
            or sum(info["families"].values()) != info["examples"]
            or not 4 <= info["blocks"] <= 500 or not 1 <= info["channels"] <= 256
            or any(info["code"].get(p.name) != sha256(p)
                   for p in (Path(__file__), Path(latent.__file__), Path(sampling.__file__)))):
        raise ValueError("Unexpected training split, extraction code, or geometry")
    shape = (info["examples"], 4*info["blocks"], latent.CONDITIONS+info["channels"])
    matrix = path/"train.f32"
    if matrix.stat().st_size != 4*np.prod(shape) or sha256(matrix) != info["sha256"]:
        raise ValueError("Training code store changed")
    # Private copy-on-write view. The training loop never writes back to it.
    return info, torch.from_numpy(np.memmap(matrix, mode="c", dtype="<f4", shape=shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "features", "checkpoint", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--examples", type=int, default=8192)
    parser.add_argument("--blocks", type=int, default=48)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=32017)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    if (args.out.exists() or min(args.batch, args.examples) < 1 or args.seed < 0
            or any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.data, args.features))):
        parser.error("Use a new directory outside the inputs and positive counts")
    torch.set_num_threads(2)
    record = build(args)
    print(record["examples"], "from", record["clips"], "clips", record["sha256"], round(record["elapsed_s"], 2))
