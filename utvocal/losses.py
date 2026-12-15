"""Reconstruction objectives for aligned 48 kHz mono signals."""
import torch
import torch.nn.functional as F

from .dsp import SR


def band_loss(output, target):
    """Penalize missing or invented energy in short frames and across the clip.

    Energy totals alone reward sustained hiss in place of brief consonants.
    A floor relative to the target band's RMS limits the effect of quiet frames.
    """
    size = 1024
    stft = torch.stft(torch.cat((output, target)), size, 240,
                      window=torch.hann_window(size, device=target.device),
                      return_complex=True, normalized=True, pad_mode="constant")
    edges = [(hz * size + SR - 1) // SR for hz in (0, 4000, 10000, 16000)]
    edges.append(size // 2 + 1)
    energy = stft.abs().square()
    bands = torch.stack([energy[:, lo:hi].mean(1) for lo, hi in zip(edges, edges[1:])], 1)
    pred, truth = bands.chunk(2, 0)
    floor = 1e-9 + truth.mean(-1, keepdim=True) * 0.0025

    def distance(a, b):
        delta = 0.5 * ((a + floor).log() - (b + floor).log())
        return F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.25)

    return distance(pred, truth) + distance(pred.mean(-1, True), truth.mean(-1, True))


def loss_fn(output, target):
    # Time-domain supervision is intentionally limited to this aligned pilot.
    loss = 0.35 * (output-target).abs().mean() / target.abs().mean().clamp_min(1e-3)
    for size in (256, 1024, 4096):
        w = torch.hann_window(size, device=target.device)
        mag = torch.stft(torch.cat((output, target)), size, size//4, window=w,
                         return_complex=True, normalized=True).abs()
        pred, truth = mag.chunk(2, 0)
        spectral = (pred-truth).square().mean().clamp_min(1e-12).sqrt()
        ref = truth.square().mean().clamp_min(1e-8).sqrt()
        log_diff = (torch.log1p(300*pred)-torch.log1p(300*truth)).abs().mean()
        loss = loss + (spectral/ref + log_diff) / 3
    return loss
