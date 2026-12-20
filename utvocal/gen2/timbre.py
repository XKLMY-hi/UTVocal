"""Predict a local spectral target from a set of independently addressable takes.

The representation contains centered log-envelope, relative band power and
flatness. Neither absolute gain nor a waveform is part of an acoustic target.
"""

import numpy as np
import torch
from torch import nn

FORMAT = "utvocal.gen2.color.v1"
ENVELOPE = slice(0, 32)
BANDS = slice(32, 44)
FLATNESS = slice(44, 48)
DIM = 48
VOWELS = "aiueo"
INPUTS = 3 * DIM + 15
DB = 100.0 / np.log(10.0)


def normalize(x):
    """Center the envelope and preserve total band energy, including after mixing."""
    v = np.array(x, dtype=np.float64, copy=True)
    if v.ndim < 1 or v.shape[-1] != DIM or not np.isfinite(v).all():
        raise ValueError("Expected finite spectral parameters")
    v[..., ENVELOPE] -= v[..., ENVELOPE].mean(axis=-1, keepdims=True)
    b = v[..., BANDS]
    b -= np.logaddexp.reduce(b * 10.0, axis=-1, keepdims=True) / 10.0
    v[..., FLATNESS] = v[..., FLATNESS].clip(0.0, 1.0)
    return v.astype("f")


def describe(pitch, effort, spectra, vowel, query_pitch, query_effort, *, votes=None):
    """Compile one vowel's evidence for one or more queries.

    Effort -1..1 is independent of recorded and target pitch. A direct take is
    represented by passing that take alone. Duplicate excerpts may share a vote.
    """
    n, e = np.asarray(pitch, float), np.asarray(effort, float)
    q, f = np.asarray(query_pitch, float), np.asarray(query_effort, float)
    v = np.asarray(spectra, float)
    if (
        n.ndim != 1
        or e.shape != n.shape
        or not len(n)
        or v.shape != (len(n), DIM)
        or q.ndim != 1
        or f.shape != q.shape
        or not len(q)
        or vowel not in range(5)
        or not np.isfinite(v).all()
        or not all(np.isfinite(x).all() for x in (n, e, q, f))
        or min(n.min(), q.min()) < 0.0
        or max(n.max(), q.max()) > 127.0
        or max(abs(e).max(), abs(f).max()) > 1.0
    ):
        raise ValueError("Invalid voice evidence, query or vowel")
    w = np.ones(len(n)) if votes is None else np.asarray(votes, float)
    if w.shape != n.shape or not (w > 0.0).all() or not np.isfinite(w).all():
        raise ValueError("Require positive finite reference weights")
    p = (n[None] - q[:, None]) / 3.0
    d = e[None] - f[:, None]
    cost = 0.5 * (p * p + (1.55 * d) ** 2)

    # Subtract the minimum before exponentiation for requests far outside coverage.
    def pool(c):
        a = w * np.exp(c.min(1, keepdims=True) - c)
        return a / a.sum(axis=1, keepdims=True)

    near = pool(cost)
    across = pool(0.5 * p * p)
    local = near @ v
    mean = np.broadcast_to(np.average(v, axis=0, weights=w), local.shape)
    p0, e0 = near @ n, near @ e
    width = np.sqrt((near @ (n * n) - p0**2).clip(0.0))
    distance = np.sqrt(2.0 * cost.min(1))
    ctx = np.column_stack(
        (
            np.broadcast_to(np.eye(5)[int(vowel)], (len(q), 5)),
            (q - 60.0) / 12.0,
            f,
            (q - p0) / 6.0,
            f - e0,
            width / 6.0,
            distance.clip(0.0, 4.0),
            (q - n.min()).clip(-12.0, 0.0) / 12.0,
            (q - n.max()).clip(0.0, 12.0) / 12.0,
            np.full(len(q), np.ptp(e) / 2),
            np.full(len(q), np.ptp(n) / 24.0),
        )
    )
    x = np.column_stack((local, mean, across @ v, ctx))
    if x.shape != (len(q), INPUTS) or not np.isfinite(x).all():
        raise ValueError("Invalid compiled color")
    return x.astype("f")


class ColorField(nn.Module):
    """Condition a residual on the voice, local register and cross-effort evidence."""

    def __init__(self, width=96, dropout=0.10):
        super().__init__()
        if type(width) is not int or not 8 <= width <= 512 or not 0 <= dropout < 1:
            raise ValueError("Invalid color field dimensions")
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(INPUTS, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, DIM),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.004)

    def forward(self, x):
        if x.shape[-1] != INPUTS:
            raise ValueError("Wrong conditioning dimension")
        here = x[..., :DIM]
        z = torch.cat(
            (
                here,
                (here - x[..., DIM : 2 * DIM]) * 3.0,
                (here - x[..., 2 * DIM : 3 * DIM]) * 3.0,
                x[..., 3 * DIM :],
            ),
            -1,
        )
        raw = self.net(z)
        # Force the prediction to recover a pinned, matching reference exactly.
        coverage = x[..., -5:-4].clamp(0.0, 1.0)
        raw = here + 0.15 * coverage * raw
        env = raw[..., ENVELOPE]
        band = raw[..., BANDS]
        return torch.cat(
            (
                env - env.mean(-1, keepdim=True),
                band - torch.logsumexp(10.0 * band, dim=-1, keepdim=True) * 0.1,
                raw[..., FLATNESS].clamp(0.0, 1.0),
            ),
            -1,
        )


@torch.inference_mode()
def predict(model, x):
    if model.training:
        raise ValueError("Set the color model to evaluation mode")
    v = model(torch.as_tensor(x, dtype=torch.float32, device=next(model.parameters()).device))
    result = v.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite acoustic target")
    return result
