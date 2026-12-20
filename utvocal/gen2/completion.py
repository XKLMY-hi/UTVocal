"""Estimate a completely unobserved vowel from other vowels of the same voice."""

from collections import Counter

import numpy as np
import torch
from torch import nn

from . import timbre
from .bank import Evidence

FORMAT = "utvocal.gen2.completion.v1"


def normalize_tensor(x):
    env, band, flat = x.split((32, 12, 4), dim=-1)
    return torch.cat(
        (
            env - env.mean(-1, keepdim=True),
            band - torch.logsumexp(band * 10.0, dim=-1, keepdim=True) * 0.1,
            flat.clamp(0.0, 1.0),
        ),
        dim=-1,
    )


def _evidence(slots, present, vowel, pitch, effort):
    if (
        slots.ndim != 3
        or slots.shape[1:] != (5, timbre.DIM)
        or not slots.is_floating_point()
        or present.shape != slots.shape[:2]
        or present.dtype != torch.bool
        or vowel.shape != slots.shape[:1]
        or pitch.shape != vowel.shape
        or effort.shape != vowel.shape
        or len(slots) == 0
        or vowel.dtype not in (torch.int32, torch.int64)
        or not ((vowel >= 0) & (vowel < 5)).all()
        or not ((pitch >= 0.0) & (pitch <= 127.0) & (effort.abs() <= 1.0)).all()
    ):
        raise ValueError("Expected complete vowel slots and one query per row")
    mask = present & (torch.arange(5, device=slots.device) != vowel[:, None])
    if not mask.any(-1).all() or not torch.isfinite(slots[mask]).all():
        raise ValueError("Need finite evidence from another vowel")
    return mask


class RelativeVowels(nn.Module):
    """Transfer vowel differences while preserving the reference's spectral offset.

    The host supplies two aiueo tables. The first specifies the contrasts at
    MIDI 60 and the second their change per octave. Only within-table differences
    are used. The pitch and effort of the observed slots are already projected
    to the requested settings by the voice field.
    """

    def __init__(self, contrasts):
        super().__init__()
        x = torch.as_tensor(contrasts, dtype=torch.float32)
        if x.shape != (2, 5, timbre.DIM) or not torch.isfinite(x).all():
            raise ValueError("Expected finite base and slope tables")
        self.register_buffer("basis", x.detach().clone())

    def forward(self, slots, present, vowel, pitch, effort):
        mask = _evidence(slots, present, vowel, pitch, effort)
        key = ((pitch - 60.0) / 12.0).clamp(-1.5, 1.5)
        typical = self.basis[0] + key[:, None, None] * self.basis[1]
        query = typical[torch.arange(len(slots), device=slots.device), vowel]
        offsets = slots + (query[:, None] - typical)
        center = torch.where(mask[..., None], offsets, 0.0).sum(1) / mask.sum(1, keepdim=True)
        return normalize_tensor(center)


class Completion(nn.Module):
    """Infer a missing vowel through a shared, pitch-conditioned voice offset.

    Each row has five vowel slots in aiueo order. Unobserved values are masked
    before pooling. The requested slot cannot serve as its own evidence.
    """

    def __init__(self, width=64, dropout=0.20):
        super().__init__()
        if type(width) is not int or not 8 <= width <= 512 or not 0.0 <= dropout < 1.0:
            raise ValueError("Invalid completion dimensions")
        self.width = width
        self.shape = nn.Sequential(
            nn.Linear(7, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, timbre.DIM),
        )
        nn.init.constant_(self.shape[-1].bias[44:], 0.18)
        self.share = nn.Parameter(torch.zeros(5, timbre.DIM))
        self.residual = nn.Sequential(
            nn.Linear(timbre.DIM + 12, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, timbre.DIM),
        )
        self.register_buffer("vowels", torch.eye(5))

    def forward(self, slots, present, vowel, pitch, effort):
        mask = _evidence(slots, present, vowel, pitch, effort)
        n = slots.shape[0]
        selected = self.vowels[vowel]
        context = torch.stack(((pitch - 60.0) / 12.0, effort), -1)
        x = torch.cat((self.vowels.expand(n, -1, -1), context[:, None].expand(-1, 5, -1)), -1)
        typical = normalize_tensor(self.shape(x))
        offset = torch.where(mask[..., None], slots - typical, 0.0)
        mean = offset.sum(1) / mask.sum(1, keepdim=True)
        v = torch.cat((mean * 3.0, mask.float(), selected, context), -1)
        delta = 0.12 * self.residual(v)
        goal = (typical * selected[..., None]).sum(1)
        return normalize_tensor(goal + self.share[vowel].sigmoid() * mean + delta)


@torch.inference_mode()
def complete(model, bank, field, request):
    """Automatic fallback only. Enforce voice, layer and pin constraints first."""
    if model.training or field.training:
        raise ValueError("Use evaluation mode for both components")
    if request.uid is not None:
        raise ValueError("A missing pin must be resolved explicitly")
    sources = [
        r
        for r in bank.takes.values()
        if r.voice == request.voice and (request.layer is None or r.layer == request.layer)
    ]
    if not sources:
        raise ValueError("No source in the requested voice or layer")
    target = timbre.VOWELS.index(request.syllable[-1])
    if any(r.syllable[-1] == request.syllable[-1] for r in sources):
        raise ValueError("Use the recorded vowel when it is available")
    x, keys, ids = [], [], []
    for i, v in enumerate(timbre.VOWELS):
        rows = sorted((r for r in sources if r.syllable[-1] == v), key=lambda r: r.uid)
        if not rows:
            continue
        counts = Counter(r.clip for r in rows)
        ids.extend(r.uid for r in rows)
        keys.append(i)
        features = timbre.describe(
            [r.pitch for r in rows],
            [r.effort or 0.0 for r in rows],
            timbre.normalize([r.spectrum for r in rows]),
            i,
            [request.midi],
            [request.effort],
            votes=[1.0 / counts[r.clip] for r in rows],
        )
        x.append(features[0])
    slots = np.zeros((1, 5, timbre.DIM), np.float32)
    slots[0, keys] = timbre.predict(field, np.stack(x))
    mask = np.zeros((1, 5), bool)
    mask[0, keys] = True
    # A fixed phonetic contrast can be supplied entirely as a registered buffer.
    first = next(model.parameters(), None)
    if first is None:
        first = next(model.buffers(), None)
    device = first.device if first is not None else torch.device("cpu")
    args = [
        torch.as_tensor(a, device=device)
        for a in [slots, mask, [target], [float(request.midi)], [float(request.effort)]]
    ]
    out = model(*args)[0].cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite vowel inference")
    notes = [r.pitch for r in sources]
    evidence = Evidence(
        tuple(ids),
        "inferred_vowel",
        any(r.effort is None for r in sources),
        True,
        not min(notes) <= request.midi <= max(notes),
        slots[0],
    )
    return out, evidence
