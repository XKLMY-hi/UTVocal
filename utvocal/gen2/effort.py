"""An optional paired weak-to-strong displacement for missing effort levels."""

import numpy as np
import torch
from torch import nn

from . import timbre

FORMAT = "utvocal.gen2.effort.v1"


class Response(nn.Module):
    """Estimate a full effort contrast at fixed identity, vowel and register.

    The evidence is compiled once at the source level. All target levels share
    that reference. The intermediate range is linear in relative log spectrum
    before band-power normalization. This lane never emits a playback gain.
    """

    def __init__(self, width=40, dropout=0.25):
        super().__init__()
        if type(width) is not int or not 8 <= width <= 512 or not 0 <= dropout < 1:
            raise ValueError("Invalid response dimensions")
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(2 * timbre.DIM + 9, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, timbre.DIM),
        )

    def forward(self, x):
        if x.shape[-1] != timbre.INPUTS:
            raise ValueError("Expected source-level features")
        here = x[..., : timbre.DIM]
        pooled = x[..., timbre.DIM : 2 * timbre.DIM]
        context = x[..., 3 * timbre.DIM :]
        h = torch.cat((here, (here - pooled) * 3.0, context[..., :8], context[..., -1:]), -1)
        return 0.15 * self.net(h)


@torch.inference_mode()
def shift(model, features, reference, source, target):
    """Apply response to a batch. Missing labels must be mapped explicitly."""
    if model.training:
        raise ValueError("Use evaluation mode")
    x = np.asarray(features, float)
    y = np.asarray(reference, float)
    if (
        x.ndim != 2
        or x.shape[1] != timbre.INPUTS
        or not len(x)
        or y.shape != (len(x), timbre.DIM)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid spectral evidence")
    a, b = [np.broadcast_to(np.asarray(q, float), (len(x),)) for q in (source, target)]
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or np.any(np.abs(a) > 1.0)
        or np.any(np.abs(b) > 1.0)
        or not np.allclose(a, x[:, -9], atol=1.0e-5)
    ):
        raise ValueError("Expected source-level evidence and efforts in [-1,1]")
    inp = torch.as_tensor(x, dtype=torch.float32, device=next(model.parameters()).device)
    delta = model(inp).cpu().numpy()
    return timbre.normalize(y + 0.5 * (b - a)[:, None] * delta)
