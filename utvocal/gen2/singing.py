"""Score-conditioned singing with fixed speaker adapters.

The time network has no access to a reference recording or speaker ID. It
predicts articulation and dynamics. Its spectral head is a conditional linear
map of a continuous phonetic basis, with bounded, time-varying modulation of
the speaker update. It cannot replace all speakers by one learned embedding.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import timbre
from .articulation_color import ROWS as ARTICULATION_ROWS
from .voiceprint import ROWS, SHAPE

FORMAT = "utvocal.singing.v2.1"
RATES = (1, 2, 4, 8, 16, 1)
RADIUS = sum(RATES)
RMS = -24.0 / timbre.DB


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.time = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.out = nn.Conv1d(width, width, 1)

    def forward(self, x, live):
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return live * (x + 0.4 * self.out(F.silu(self.time(live * h))))


class SingingModel(nn.Module):
    """One acoustic generator shared by every voice. No enrollment cache."""

    def __init__(self, features, prior, width=64):
        super().__init__()
        prior = torch.as_tensor(np.array(prior, copy=True), dtype=torch.float32)
        if prior.shape != SHAPE or not torch.isfinite(prior).all():
            raise ValueError("Invalid shared voice law")
        self.width = width
        self.features = features
        self.register_buffer("prior", prior)
        self.register_buffer(
            "scale", torch.tensor([0.21] * 32 + [0.23] * 12 + [0.25] * 4)
        )
        self.symbols = nn.Linear(features, width)
        self.blocks = nn.ModuleList([Block(width, d) for d in RATES])
        self.readout = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 98),
        )
        nn.init.normal_(self.readout[-1].weight, std=0.008)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, score, coordinates, adapters, shares=None, *, articulation=None):
        """Inputs are B×T×F, B×T×K, B×K×D or B×S×K×D, and optional B×T×S.

        The last three score columns are vocal level, unvoiced onset and
        articulation gate. Pitch and timing are external to the predictor.
        """
        if (
            score.ndim != 3
            or score.shape[-1] != self.features
            or coordinates.shape != (*score.shape[:2], ROWS)
            or adapters.ndim not in (3, 4)
            or adapters.shape[0] != score.shape[0]
            or adapters.shape[-2:] != SHAPE
        ):
            raise ValueError("Invalid singing inputs")
        if shares is None:
            if adapters.ndim != 3:
                raise ValueError("Supply timing for multiple speakers")
            identity = torch.bmm(coordinates, adapters)
        else:
            if (
                adapters.ndim != 4
                or not adapters.shape[1]
                or shares.shape != (*score.shape[:2], adapters.shape[1])
            ):
                raise ValueError("Wrong voice lane")
            identity = sum(
                torch.bmm(coordinates, a) * w.unsqueeze(-1)
                for a, w in zip(adapters.unbind(1), shares.unbind(2), strict=True)
            )

        live = score[:, :, :1]
        h = (self.symbols(score) * live).transpose(1, 2)
        for block in self.blocks:
            h = block(h, live.transpose(1, 2))
        raw = self.readout(h.transpose(1, 2))
        level, unvoiced, gate = score[:, :, -3:].split(1, -1)
        energy = RMS + level + 0.20 * raw[:, :, :1]
        strength = torch.sigmoid(1.20 - 2.8 * unvoiced + 2.0 * raw[:, :, 1:2])

        shared = coordinates @ self.prior
        neutral = self.prior[:1] + gate * (shared - self.prior[:1])
        # The voiced response stays near unit slope even for an unseen voice.
        modulation = 1.0 + 0.16 * torch.tanh(raw[:, :, 50:])
        spectral = neutral + self.scale * raw[:, :, 2:50] + gate * modulation * identity
        if articulation is not None:
            # Only phonetic activations vary over time. Each singer contributes
            # one fixed matrix for the entire performance, regardless of length.
            activations, accents = articulation
            if activations.shape != (
                *score.shape[:2],
                ARTICULATION_ROWS,
            ) or accents.shape != (*adapters.shape[:-2], ARTICULATION_ROWS, timbre.DIM):
                raise ValueError("Wrong articulation adapter layout")
            if shares is None:
                spectral = spectral + torch.bmm(activations, accents)
            else:
                for a, w in zip(accents.unbind(1), shares.unbind(2), strict=True):
                    spectral = spectral + torch.bmm(activations, a) * w.unsqueeze(-1)
        env = spectral[:, :, :32]
        band = F.log_softmax(10.0 * spectral[:, :, 32:44], dim=-1) * 0.1
        flat = spectral[:, :, 44:].clamp(0.0, 1.0)
        return torch.cat(
            (energy, strength, env - env.mean(-1, keepdim=True), band, flat), -1
        )
