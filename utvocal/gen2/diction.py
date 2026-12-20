"""Independent Japanese attack timing. No performed marks enter the predictor."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .performer import FEATURES, SR, clock

FORMAT = "utvocal.gen2.diction.v1"
INITIALS = ("", *"k ky g gy s sh z j t ty ch ts d n ny h hy f b by p py m my y r ry w".split())
NUCLEI = tuple("aiueoN")
PHONE_DIM = len(INITIALS) + len(NUCLEI)
DIM = FEATURES + 3 * PHONE_DIM


@dataclass(frozen=True)
class Syllable:
    start: int
    end: int
    midi: int
    initial: str
    nucleus: str

    def __post_init__(self):
        if (
            any(type(x) is not int for x in (self.start, self.end, self.midi))
            or not 0 <= self.midi <= 127
            or self.start < 0
            or self.end - self.start < 4
            or self.initial not in INITIALS
            or self.nucleus not in NUCLEI
        ):
            raise ValueError("Invalid written syllable")

    @property
    def onset(self):
        if self.nucleus == "N" or self.initial in ("r", "ry", "m", "my", "n", "ny", "y", "w"):
            return 1
        if self.initial in ("g", "gy", "b", "by", "d", "z", "j"):
            return 2
        return 3 if self.initial else 0


def inputs(notes):
    """Assemble current and adjacent phones, never reaching across a rest."""
    seq = tuple(notes)
    if not seq or not all(isinstance(n, Syllable) for n in seq):
        raise ValueError("Expected a nonempty syllable sequence")
    score = [(n.start, n.end, n.midi, n.onset) for n in seq]
    g = clock(score, seq[-1].end)
    c = [INITIALS.index(n.initial) for n in seq]
    v = [NUCLEI.index(n.nucleus) for n in seq]
    phones = np.column_stack((np.eye(len(INITIALS))[c], np.eye(len(NUCLEI))[v]))
    prev, cur, nxt = g.neighbors.T
    return np.column_stack(
        (
            g.features,
            phones,
            phones[prev] * (prev != cur)[:, None],
            phones[nxt] * (nxt != cur)[:, None],
        )
    ).astype("f")


class Diction(nn.Module):
    """Predict the vowel landing and the consonant length in milliseconds."""

    def __init__(self, width=48, dropout=0.20):
        super().__init__()
        if type(width) is not int or not 8 <= width <= 512 or not 0.0 <= dropout < 1.0:
            raise ValueError("Invalid diction dimensions")
        self.width = width
        self.offset = nn.Linear(PHONE_DIM, 2)
        self.body = nn.Sequential(
            nn.Linear(DIM, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, features):
        if features.shape[-1] != DIM:
            raise ValueError("Wrong phonetic context")
        center = features[..., FEATURES : FEATURES + PHONE_DIM]
        landing, width = (self.offset(center) + self.body(features)).unbind(-1)
        b = 200.0 * torch.tanh(0.30 * landing)
        duration = (0.5 + 239.5 * torch.sigmoid(width - 0.65)) * (1.0 - center[..., 0])
        return torch.stack((b - duration, b), -1)


def project(notes, offsets):
    """Project predicted marks into the original clock with consonant pre-roll."""
    seq = tuple(notes)
    data = np.asarray(offsets, float)
    if (
        not seq
        or data.shape != (len(seq), 2)
        or not np.isfinite(data).all()
        or any(r.end > s.start for r, s in zip(seq, seq[1:]))
    ):
        raise ValueError("Expected ordered syllables and two offsets per note")
    out = []
    for i, (note, (x, y)) in enumerate(zip(seq, data, strict=True)):
        a = note.start
        left = a - round(0.22 * SR)
        if i:
            p = seq[i - 1]
            left = max(left, (p.start + p.end) // 2 if p.end == a else p.end)
        right = min(a + round(0.18 * SR), (a + note.end - 1) // 2)
        minimum = min(round(0.005 * SR), max(1, (right - left) // 2)) if note.initial else 0
        target = a + round(np.clip(y, -240.0, 200.0) * SR / 1000)
        vowel = min(right, max(left + minimum, target))
        start = a + round(np.clip(x, -240.0, 200.0) * SR / 1000)
        start = (
            min(vowel - minimum, max(left, vowel - round(0.24 * SR), start)) if minimum else vowel
        )
        out.append((start, vowel))
    return np.asarray(out, dtype=np.int64)


@torch.inference_mode()
def predict(model, notes):
    if model.training:
        raise ValueError("Set diction to evaluation mode")
    seq = tuple(notes)
    x = torch.as_tensor(inputs(seq), device=next(model.parameters()).device)
    return project(seq, model(x).cpu().numpy())
