"""Optional phrase-style hint from a separate, explicitly chosen singing example.

This lane never consumes OTO takes and never copies a pitch curve. A short or
insufficiently voiced example returns no suggestion. The notation-only path
does not call this module.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .performer import HOP, SR

FORMAT = "utvocal.gen2.sustain.v1"
WIDTH = 128
STEP = 32
DIM = 12


@dataclass(frozen=True)
class Observation:
    features: tuple[float, ...]
    windows: int
    rate: float | None
    depth: float | None


def observe(cents, voiced):
    """Summarize local periodic motion on the same 5 ms clock as the editor."""
    f = np.asarray(cents, float)
    on = np.asarray(voiced)
    if (
        f.ndim != 1
        or not np.isfinite(f).all()
        or on.dtype != bool
        or on.shape != f.shape
        or (abs(f[on]) > 7000.0).any()
    ):
        raise ValueError("Expected one finite curve and a boolean voiced mask")
    if len(f) < WIDTH + 2 * STEP:
        return None

    def windows(x):
        return np.lib.stride_tricks.sliding_window_view(x, WIDTH)[::STEP]

    live = windows(on)
    # Reject isolated short samples, sparse pitch and abrupt register errors.
    hits = np.flatnonzero(on)
    if len(hits) < WIDTH:
        return None
    filled = np.interp(np.arange(len(f)), hits, f[hits])
    view = windows(filled)
    eligible = (live.mean(1) >= 0.90) & (abs(np.diff(view, axis=1)).max(1) < 110.0)
    y = view[eligible]
    if len(y) < 3:
        return None
    t = (np.arange(WIDTH) - (WIDTH - 1) * 0.5) * HOP / SR
    # Remove the local linear drift before looking for repeated motion.
    q = np.linalg.qr(np.column_stack((np.ones(WIDTH), t)))[0]
    residual = y - (y @ q) @ q.T
    hz = np.arange(3.5, 8.51, 0.25)
    angle = 2.0 * np.pi * hz[:, None] * t[None]
    bases = np.stack((np.sin(angle), np.cos(angle)), axis=-1)
    bases = bases - q @ (q.T @ bases)
    vector = np.einsum("fdt,nt->nfd", np.linalg.pinv(bases), residual, optimize=True)
    corr = np.einsum("ftd,nt->nfd", bases, residual, optimize=True)
    power = (corr * vector).sum(-1)
    index = power.argmax(1)
    i = np.arange(len(y))
    strength = (power[i, index] / (residual**2).sum(1).clip(1.0e-6)).clip(0.0, 1.0)
    depth = np.linalg.norm(vector[i, index], axis=1)
    energy = np.minimum(1.0, depth / 36.0) * np.minimum(1.0, 140.0 / depth.clip(1.0))
    presence = strength * energy
    rate = hz[index]
    coherent = (strength > 0.5) & (depth >= 15.0) & (depth <= 150.0)
    audible = coherent.sum() >= 3
    stat = np.column_stack((presence, strength, energy, coherent))
    z = np.r_[stat.mean(0), np.quantile(stat, 0.5, axis=0), np.quantile(stat, 0.85, axis=0)]
    return Observation(
        tuple(z.tolist()),
        len(y),
        float(np.median(rate[coherent])) if audible else None,
        float(np.median(depth[coherent])) if audible else None,
    )


class Sustain(nn.Module):
    """An optional classifier predicting an example's tendency to use vibrato."""

    def __init__(self):
        super().__init__()
        self.score = nn.Linear(DIM, 1)

    def forward(self, x):
        return self.score(x).squeeze(-1)


@torch.inference_mode()
def suggest(model, observation):
    """Return a bounded style suggestion. This is never a per-note decision."""
    if model.training:
        raise ValueError("Use evaluation mode")
    if observation is None:
        return None
    if (
        not isinstance(observation, Observation)
        or len(observation.features) != DIM
        or observation.windows < 3
        or not np.isfinite(observation.features).all()
    ):
        raise ValueError("Invalid motion evidence")
    x = torch.tensor(
        observation.features, dtype=torch.float32, device=next(model.parameters()).device
    )
    p = float(torch.sigmoid(model(x)).cpu())
    if not np.isfinite(p):
        raise ValueError("Invalid style hint")
    return p


def options(model, observation):
    """Convert a style hint into editable planner options.

    A negative example can reduce automatic density, but explicit note choices
    keep their own depth. Missing evidence leaves the caller's defaults intact.
    """
    value = suggest(model, observation)
    return {} if value is None else {"density": value}
