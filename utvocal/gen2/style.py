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


@dataclass(frozen=True)
class Holds:
    """Aggregate evidence only. No melody, syllables or note timings are retained."""

    count: int = 0
    periodic: int = 0
    total_depth: float = 0.0
    total_rate: float = 0.0

    def __post_init__(self):
        if (
            type(self.count) is not int
            or type(self.periodic) is not int
            or not 0 <= self.periodic <= self.count
            or not 0.0 <= self.total_depth <= 150.0 * self.periodic
            or (self.periodic > 0 and self.total_depth == 0.0)
            or not 3.5 * self.periodic <= self.total_rate <= 8.5 * self.periodic
        ):
            raise ValueError("Invalid sustain evidence")

    def __add__(self, other):
        if not isinstance(other, Holds):
            return NotImplemented
        return Holds(
            self.count + other.count,
            self.periodic + other.periodic,
            self.total_depth + other.total_depth,
            self.total_rate + other.total_rate,
        )

    def options(self, *, motion=True):
        if self.count < 3:
            return {}
        result = {"scope": "score", "density": (self.periodic + 1) / (self.count + 2)}
        if motion and self.periodic >= 3:
            n = self.periodic
            result["motion"] = (self.total_depth / n, self.total_rate / n, n / (n + 4))
        return result


def _hold(t, y):
    """Fit a periodic component after removing a smooth pitch approach."""
    if np.ptp(t) < 0.36 or (abs(np.diff(y)) > 180.0).any():
        return Holds()
    u = t - t.mean()
    q = np.linalg.qr(np.stack((np.ones(len(t)), u, u * u), -1))[0]
    residual = y - q @ (q.T @ y)
    power = residual @ residual
    if power < len(y) * 25.0:
        return Holds(1)
    hz = np.arange(3.5, 8.51, 0.125)
    a = 2.0 * np.pi * hz[:, None] * u
    h = np.stack((np.sin(a), np.cos(a)), -1)
    h -= q @ (q.T @ h)
    coef = np.linalg.pinv(h) @ residual
    fit = (h @ coef[..., None])[..., 0]
    error = np.square(fit - residual).sum(1)
    k = int(error.argmin())
    rate = float(hz[k])
    depth = float(np.linalg.norm(coef[k]))
    if depth > 150.0:
        return Holds()
    if depth < 18.0 or rate * np.ptp(t) < 2.0 or error[k] > 0.5 * power:
        return Holds(1)
    for part in np.array_split(np.arange(len(y)), 2):
        comp = fit[k, part]
        if residual[part] @ comp < 0.2 * (comp @ comp):
            return Holds(1)
    return Holds(1, 1, depth, rate)


def demonstration(spans, samples, cents):
    """Summarize an explicitly selected, scored performance on a 48 kHz clock.

    Only include reliable voiced observations. Sample positions may be sparse.
    A reference without enough voiced long notes yields no recommendation.
    """
    ranges, at, values = np.asarray(spans), np.asarray(samples), np.asarray(cents, float)
    if (
        ranges.ndim != 2
        or ranges.shape[1] != 2
        or len(ranges) == 0
        or not np.issubdtype(ranges.dtype, np.integer)
        or (ranges[:, 0] < 0).any()
        or (ranges[:, 1] <= ranges[:, 0]).any()
        or (ranges[:-1, 1] > ranges[1:, 0]).any()
        or at.ndim != 1
        or at.shape != values.shape
        or (at < 0).any()
        or (at[1:] <= at[:-1]).any()
        or not np.issubdtype(at.dtype, np.integer)
        or not np.isfinite(values).all()
        or (abs(values) > 7000.0).any()
    ):
        raise ValueError("Expected ordered note spans and reliable voiced observations")
    result = Holds()
    for a, b in ranges:
        if b - a < 0.65 * SR:
            continue
        low, high = a + 0.12 * SR, min(b - 0.08 * SR, a + 0.96 * SR)
        i, j = np.searchsorted(at, [low, high])
        if j - i < 32:
            continue
        t = (at[i:j] - low) / SR
        if np.ptp(t) < 0.8 * (high - low) / SR or np.diff(t).max() > 0.06:
            continue
        result += _hold(t, values[i:j])
    return result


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
