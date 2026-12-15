"""Training corpus, evaluation and checkpoint handling."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .codec import analyze
from .dsp import SR
from .losses import loss_fn
from .provenance import check_manifest, sha256


def read_set(folder, device):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    check_manifest(manifest)
    examples = []
    for item in manifest["clips"]:
        path = folder / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Changed input: {path}")
        x, rate = sf.read(path, dtype="float32")
        if (rate != SR or x.ndim != 1 or not np.isfinite(x).all()
                or len(x) != item["samples"] or len(x) < SR or np.max(np.abs(x)) < 1e-7):
            raise ValueError(path)
        controls = analyze(x)
        examples.append((item, torch.from_numpy(x)[None].to(device),
                         torch.from_numpy(controls)[None].to(device)))
    return examples


@torch.no_grad()
def evaluate(model, examples, folder=None):
    metrics = {}
    # Don't make training depend on how often or on which files evaluation runs.
    with torch.random.fork_rng(devices=[0] if examples[0][1].is_cuda else []):
        torch.manual_seed(421)
        for item, x, p in examples:
            controls, tone, noise = model.prepare(x, p)
            z = model.encode(x, controls)
            y = model.decode(z, controls, tone, noise)
            muted = model.decode(torch.zeros_like(z), controls, tone, noise)
            if not torch.isfinite(y).all() or y.shape != x.shape:
                raise RuntimeError("Invalid output")
            snr = 10 * torch.log10(x.square().mean() / (x-y).square().mean().clamp_min(1e-12))
            key = Path(item["file"]).stem
            metrics[key] = dict(role=item["role"], loss=loss_fn(y, x).item(),
                                snr_db=snr.item(), zero_z_loss=loss_fn(muted, x).item(),
                                peak=y.abs().max().item())
            if folder:
                # Single common scale for both clips preserves relative loudness.
                gain = .9 / max(.9, x.abs().max().item(), y.abs().max().item())
                a, b = [v[0].cpu().numpy() * gain for v in (x, y)]
                pair = np.concatenate((a, np.zeros(SR//2), b))
                for suffix, signal in (("original", a), ("recon", b), ("ab", pair)):
                    sf.write(folder/f"{key}_{suffix}.wav", signal, SR, subtype="PCM_24")
    return metrics
