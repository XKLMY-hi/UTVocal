"""Fit voiced harmonic magnitudes from a frozen pilot, including pitch interventions."""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from utvocal.dsp import HOP, SR
from utvocal.harmonics import FORMAT, HarmonicHead, confidence, features, sample_bins
from utvocal.inference import LocalCodec
from utvocal.provenance import sha256
from utvocal.training import read_set


@torch.no_grad()
def prepare(model, head, x, p):
    controls = model.controls(p)
    z = model.encode(x, controls)
    sources = model.sources(p, torch.Generator(device=x.device).manual_seed(421))
    spec = sum(model.components(z, controls, *sources)) * model.scale
    win = torch.hann_window(2048, device=x.device)
    pad = (len(win)-HOP)//2
    frames = F.pad(x, (pad, pad)).unfold(1, len(win), HOP)
    spectrum = torch.fft.rfft(frames * win, n=4096).abs() * (2 / win.sum())
    cents = p[..., 23:24]
    hz = 440 * torch.exp2(cents/1200)
    magnitude = sample_bins(spectrum, head.orders*hz*4096/SR)
    log_amp = F.normalize(magnitude, dim=-1).clamp_min(1e-5).log()
    return features(spec, p), cents, confidence(p), log_amp


def objective(head, batch, shift):
    detail, cents, weight, measured = batch
    # Sample the original log envelope at the requested harmonic frequencies.
    # This is a synthetic teacher, not a recording of the singer at another pitch.
    pos = head.orders * torch.exp2(shift/1200) - 1
    label = sample_bins(measured, pos.expand_as(measured))
    frequency = head.orders * 440 * torch.exp2((cents + shift)/1200)
    valid = (frequency < 6500) & (pos < measured.size(-1))
    prediction = head(detail, cents+shift)

    def profile(log_amp):
        return F.normalize(log_amp.clamp(-14, 4).exp()*valid, dim=-1)

    pred, ref = profile(prediction), profile(label)
    spectral = (pred-ref).square().sum(-1, keepdim=True)
    delta = (pred+.001).log() - (ref+.001).log()
    log_error = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
    loss = spectral + .4*log_error.sum(-1, keepdim=True)/valid.sum(-1, keepdim=True).clamp_min(1)
    return (loss*weight).sum()/weight.sum().clamp_min(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/multi"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unshifted", action="store_true", help="Disable paired pitch training")
    args = parser.parse_args()
    if args.steps < 1 or args.out.exists():
        parser.error("Use positive steps and a new output directory")
    torch.set_num_threads(4)
    torch.manual_seed(912)
    codec = LocalCodec(args.checkpoint, args.device)
    manifest = sha256(args.data / "manifest.json")
    if codec.training_info.get("manifest") != manifest:
        raise ValueError("Parent and training set must agree")
    head = HarmonicHead().to(args.device)
    training = [prepare(codec.model, head, x, p)
                for item, x, p in read_set(args.data, args.device)
                if item["role"] in ("train", "extra") and item["family"] == "ojama"]
    if not training:
        parser.error("No training vocals")
    args.out.mkdir(parents=True)
    info = dict(format=FORMAT, parent=codec.checkpoint, manifest=manifest,
                seed=912, unshifted=args.unshifted, device=args.device,
                torch=str(torch.__version__), songs=len(training), history=[])
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    rng = np.random.default_rng(info["seed"])
    print("train", len(training), "parameters", sum(p.numel() for p in head.parameters()))
    start = time.perf_counter()
    for i in range(args.steps):
        batch = []
        for _ in range(4):
            record = training[rng.integers(len(training))]
            offset = rng.integers(record[0].size(1)-199)
            batch.append([field[:, offset:offset+200] for field in record])
        crops = [torch.cat(parts) for parts in zip(*batch)]
        offsets = [0, 0, int(rng.integers(-400, -49)), int(rng.integers(50, 401))]
        shift = torch.tensor(offsets, device=args.device).view(-1, 1, 1).float()
        if args.unshifted:
            shift.zero_()
        if i == int(args.steps*.8):
            opt.param_groups[0]["lr"] = .00025
        loss = objective(head, crops, shift)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if (i+1) % 300 == 0 or i+1 == args.steps:
            info["step"] = i+1
            info["history"].append(dict(step=i+1, batch_loss=loss.item()))
            tmp = args.out / "head.tmp"
            torch.save(dict(model=head.state_dict(), **info), tmp)
            tmp.replace(args.out / "head.pt")
            print(i+1, round(loss.item(), 5), round(time.perf_counter()-start, 1), flush=True)
    (args.out/"training.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
