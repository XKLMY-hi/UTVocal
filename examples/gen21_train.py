"""Tiny acoustic training example using only generated note features.

Run from the framework root with python -m examples.gen21_train --device cpu.
This checks the public SingingModel and autograd. It does not build the audio
generator used in the listening examples. Nothing is read from or saved to disk.
"""

import argparse
import math

import numpy as np
import torch

from examples.audio_device_check import backend
from utvocal.gen2 import singing, voiceprint


def fixture(device):
    """Two parameterized voices share a clock. Short rests mask the loss."""
    t = np.arange(96)
    phase = (t % 24) / 24
    vowel = t // 24
    active = (phase < 0.9).astype(float)
    start = (phase < 0.12).astype(float)
    arc = np.sin(np.pi * phase) * active
    score = np.column_stack(
        (active, phase, vowel / 4, arc, 0.05 * arc, start, 1 - start)
    )
    coordinates = voiceprint.basis(vowel, 60 + 2 * vowel, 0.0)
    colors = np.zeros((2, *voiceprint.SHAPE))
    curve = np.cos(np.linspace(0, 2 * np.pi, 32, endpoint=False))
    colors[:, 0, :32] = np.array([[-0.06], [0.06]]) * curve

    target = np.zeros((2, len(t), 50))
    target[:, :, 0] = singing.RMS + 0.09 * arc
    target[:, :, 1] = 0.85 - 0.72 * start
    target[:, :, 2:34] = (
        colors[:, :1, :32] * (1 - start)[None, :, None] + 0.05 * arc[:, None] * curve
    )
    target[:, :, 34:46] = -math.log(12) / 10
    target[:, :, 46:] = (0.08 + 0.16 * start)[:, None]

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    def pair(x):
        return tensor(np.stack([x, x]))

    return (pair(score), pair(coordinates), tensor(colors)), tensor(target)


def acoustic_loss(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != target.shape[:2]:
        raise ValueError("Incompatible targets or time mask")
    if not mask.any().item():
        raise ValueError("At least one active frame is required")
    error = (prediction - target).square().mean(dim=-1)
    return (error * mask).sum() / mask.sum()


def run(device, steps=24):
    if steps < 1:
        raise ValueError("Use at least one update")
    torch.manual_seed(21)
    args, target = fixture(device)
    model = singing.SingingModel(7, np.zeros(voiceprint.SHAPE), width=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, foreach=False)
    mask = args[0][:, :, 0]

    def objective():
        return acoustic_loss(model(*args), target, mask)

    initial = float(objective().detach())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        if not norm.item() > 0:
            raise RuntimeError("Empty gradient")
        optimizer.step()
    with torch.no_grad():
        final = float(objective())
    if not (math.isfinite(initial) and 0 <= final < initial):
        raise RuntimeError("The synthetic task did not improve")
    return initial, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda", "npu"), default="cpu")
    options = parser.parse_args()
    torch.set_num_threads(1)
    device, _ = backend(options.device)
    start, end = run(device)
    print(f"{device} | 24 synthetic acoustic updates | MSE {start:.6f} -> {end:.6f}")
