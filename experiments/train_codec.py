"""Small end-to-end conditional autoencoder for local overfit and holdout checks."""
import argparse
import json
import time
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from utvocal.codec import Pilot, analyze
from utvocal.augmentation import resonance
from utvocal.dsp import HOP
from utvocal.losses import loss_fn, band_loss
from utvocal.provenance import sha256
from utvocal.training import evaluate, read_set


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data/phase0"))
    parser.add_argument("--out", type=Path, default=Path("outputs/phase0"))
    parser.add_argument("--steps", type=int, default=500, help="Total optimizer steps including resume")
    parser.add_argument("--wave-weight", type=float, default=0.,
                        help="Extra relative waveform RMS loss during training only")
    parser.add_argument("--band-weight", type=float, default=0.)
    parser.add_argument("--resonance", action="store_true",
                        help="Pair every fourth multi-song crop with a synthetic resonance")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--resume", type=Path, help="Restore exact experiment settings and optimizer")
    init.add_argument("--init-from", type=Path, help="Start a new controlled branch from model weights only")
    parser.add_argument("--lr", type=float, help="Fixed learning rate instead of the pilot schedule")
    args = parser.parse_args(argv)
    if args.steps < 1 or not np.isfinite(args.wave_weight) or args.wave_weight < 0:
        parser.error("Use positive --steps and nonnegative --wave-weight")
    if not np.isfinite(args.band_weight) or args.band_weight < 0:
        parser.error("Use nonnegative --band-weight")
    if args.lr is not None and (not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Use positive --lr")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    existing = out / "checkpoint.pt"
    if existing.exists() and (not args.resume or args.resume.resolve() != existing.resolve()):
        parser.error("Output already contains a checkpoint. Choose a new directory or resume it.")
    examples = read_set(args.data, args.device)
    train = [(x,p) for item,x,p in examples if item["role"] in ("train", "extra")]
    monitoring = [e for e in examples if e[0]["role"] in ("train", "holdout")]
    final = [e for e in examples if e[0]["role"] != "extra"]
    model = Pilot().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    fingerprint = sha256(args.data / "manifest.json")
    config = dict(wave_weight=args.wave_weight, band_weight=args.band_weight, lr=args.lr,
                  resonance=args.resonance)
    if args.resonance and len(train) <= 2:
        parser.error("--resonance requires the multi-song 1 s training schedule")
    probes = []
    if args.resonance:
        for i in range(64):
            audio = resonance(12340 + i)
            probes.append((torch.tensor(audio[None], device=args.device),
                           torch.tensor(analyze(audio)[None], device=args.device)))
    parent = None
    step, history = 0, []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if fingerprint != state["manifest"]:
            raise ValueError("Input manifest changed since checkpoint")
        for key, value in config.items():
            if state.get(key, None if key == "lr" else 0.) != value:
                raise ValueError(f"Resume requires original {key}")
        parent = state.get("parent")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        if args.steps < step:
            parser.error("--steps precedes checkpoint")
    else:
        if args.init_from:
            state = torch.load(args.init_from, map_location="cpu", weights_only=True)
            if state["manifest"] != fingerprint:
                raise ValueError("A paired experiment must use its parent's data manifest")
            model.load_state_dict(state["model"])
            parent = sha256(args.init_from)
        history.append(dict(step=0, scores=evaluate(model, monitoring)))
    print(args.device, "parameters", sum(t.numel() for t in model.parameters()),
          "train", len(train), "holdout", len(examples)-len(train), flush=True)
    start = time.perf_counter()
    while step < args.steps:
        # Equal exposure per clip. Use reproducible 1 s crops in the multi-song run.
        torch.manual_seed(10000 + step)
        x, p = train[step % len(train)]
        if len(train) > 2:
            start_frame = int(np.random.default_rng(step).integers(0, p.size(1)-199))
            x = x[:, start_frame*HOP:(start_frame+200)*HOP]
            p = p[:, start_frame:start_frame+200]
            if probes and step % 4 == 0:
                aux_x, aux_p = probes[(step // 4) % len(probes)]
                x, p = torch.cat((x, aux_x)), torch.cat((p, aux_p))
            opt.param_groups[0]["lr"] = .001 if step < 1800 else .0003
        if args.lr is not None:
            opt.param_groups[0]["lr"] = args.lr
        y = model(x, p)
        loss = loss_fn(y, x)
        if args.wave_weight:
            loss = loss + args.wave_weight * (y-x).norm() / x.norm().clamp_min(1e-5)
        if args.band_weight:
            loss = loss + args.band_weight * band_loss(y, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        step += 1
        if step % 100 == 0 or step == args.steps or step == 1:
            scores = evaluate(model, monitoring)
            history.append(dict(step=step, scores=scores))
            print(step, round(time.perf_counter()-start, 1),
                  {k:round(v["loss"], 4) for k,v in scores.items()}, flush=True)
            tmp = out / "checkpoint.tmp"
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                            step=step, history=history, manifest=fingerprint,
                            parent=parent, **config), tmp)
            tmp.replace(out / "checkpoint.pt")
    result = dict(device=args.device, torch=str(torch.__version__), steps=step,
                  parent=parent, **config,
                  seconds_this_run=time.perf_counter()-start, manifest=fingerprint,
                  history=history, scores=evaluate(model, final, out))
    if args.device == "cuda":
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["scores"]), flush=True)


if __name__ == "__main__":
    main()
