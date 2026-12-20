"""Optional voiced-color gestures with explicit note windows. No breath events."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import timbre
from .completion import normalize_tensor

FORMAT = "utvocal.gen2.gesture.v1"


class GestureField(nn.Module):
    """Predict a relative spectral change from source color, vowel and written key."""

    def __init__(self, choices, width=48, dropout=0.25):
        super().__init__()
        if (
            type(choices) is not int
            or not 1 <= choices <= 128
            or type(width) is not int
            or not 8 <= width <= 512
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("Invalid gesture dimensions")
        self.count = choices
        self.width = width
        self.register_buffer("vowels", torch.eye(5))
        self.shared = nn.Sequential(
            nn.Linear(timbre.DIM + 6, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.head = nn.Linear(width, timbre.DIM * choices)
        self.offset = nn.Parameter(torch.zeros(choices, timbre.DIM))

    def forward(self, source, vowel, pitch, choice):
        if (
            source.ndim != 2
            or not len(source)
            or source.shape[1] != timbre.DIM
            or any(z.shape != source.shape[:1] for z in (vowel, pitch, choice))
            or not source.is_floating_point()
            or not torch.isfinite(source).all()
            or any(z.dtype not in (torch.int32, torch.int64) for z in (vowel, choice))
            or not (
                (pitch >= 0.0)
                & (pitch <= 127.0)
                & (vowel >= 0)
                & (vowel < 5)
                & (choice >= 0)
                & (choice < self.count)
            ).all()
        ):
            raise ValueError("Expected one valid source and choice per note")
        x = torch.cat((source, self.vowels[vowel], ((pitch - 60.0) / 12.0)[:, None]), -1)
        r = self.head(self.shared(x)).reshape(len(x), self.count, timbre.DIM)
        selected = r[torch.arange(len(x), device=x.device), choice]
        change = self.offset[choice] + 0.15 * selected
        return normalize_tensor(source + change)


@dataclass(frozen=True)
class Gesture:
    """A gesture follows a written note. Its interval uses fractions of that note."""

    note: int
    choice: int
    amount: float = 1.0
    start: float = 0.0
    end: float = 1.0

    def __post_init__(self):
        if (
            type(self.note) is not int
            or self.note < 0
            or type(self.choice) is not int
            or self.choice < 0
            or not all(type(x) in (float, int) for x in (self.amount, self.start, self.end))
            or not 0.0 <= self.amount <= 1.0
            or not 0.0 <= self.start < self.end <= 1.0
        ):
            raise ValueError("Invalid gesture, interval or amount")


def by_key(midi, low, high, choice, *, amount=1.0, start=0.0, end=1.0):
    """Expand an inclusive range on written MIDI keys, before bends or take selection."""
    keys = np.asarray(midi)
    if (
        keys.ndim != 1
        or not np.issubdtype(keys.dtype, np.integer)
        or type(low) is not int
        or type(high) is not int
        or not 0 <= low <= high <= 127
        or not ((keys >= 0) & (keys <= 127)).all()
    ):
        raise ValueError("Expected MIDI keys and an ordered range")
    Gesture(0, choice, amount, start, end)
    return tuple(
        Gesture(int(i), choice, amount, start, end)
        for i in np.flatnonzero((keys >= low) & (keys <= high))
    )


@torch.inference_mode()
def apply(model, spectrum, index, voiced, position, vowels, midi, gestures):
    """Change only vowel frames in the requested intervals, preserving local motion.

    Position is the fraction of a written note at each frame. Vowel -1 excludes
    an unsupported note. Adjacent actions may share an endpoint. Overlapping
    actions must be resolved by the host before rendering.
    """
    rows = tuple(gestures)
    x, j, on, t = map(np.asarray, (spectrum, index, voiced, position))
    v, n = map(np.asarray, (vowels, midi))
    if (
        model.training
        or x.ndim != 2
        or not len(x)
        or x.shape[1] != timbre.DIM
        or not np.issubdtype(x.dtype, np.floating)
        or not np.isfinite(x).all()
        or any(a.shape != x.shape[:1] for a in (j, on, t))
        or on.dtype != bool
        or not np.issubdtype(j.dtype, np.integer)
        or not np.isfinite(t).all()
        or v.ndim != 1
        or n.shape != v.shape
        or not len(v)
        or not np.issubdtype(v.dtype, np.integer)
        or not ((v >= -1) & (v < 5)).all()
        or not ((n >= 0) & (n <= 127)).all()
        or not ((j >= 0) & (j < len(v))).all()
    ):
        raise ValueError("Expected an evaluated field and aligned note controls")
    seen = {}
    ids = []
    anchors = []
    ramps = []
    selected = []
    for g in rows:
        if (
            not isinstance(g, Gesture)
            or g.note >= len(v)
            or g.choice >= model.count
            or v[g.note] < 0
        ):
            raise ValueError("Unsupported note or gesture")
        intervals = seen.setdefault(g.note, [])
        if any(g.start < b and a < g.end for a, b in intervals):
            raise ValueError("Conflicting gestures")
        intervals.append((g.start, g.end))
        if g.amount == 0.0:
            continue
        source = np.flatnonzero((j == g.note) & on)
        target = source[(t[source] >= g.start) & (t[source] < g.end)]
        if len(target) < 3:
            raise ValueError("Not enough vowel frames for this gesture")
        edge = np.minimum(target - target[0], target[-1] - target)
        u = np.minimum(1.0, edge / min(8.0, float(edge.max())))
        weight = g.amount * u * u * (3.0 - 2.0 * u)
        central = source[len(source) // 4 : len(source) - len(source) // 4]
        anchors.append(timbre.normalize(x[central].mean(0, dtype=float)))
        ids.append(target)
        ramps.append(weight)
        selected.append(g)
    result = x.copy()
    if not selected:
        return result
    notes = [g.note for g in selected]
    device = next(model.parameters()).device
    params = [
        torch.as_tensor(z, dtype=dtype, device=device)
        for z, dtype in (
            (np.stack(anchors), torch.float32),
            (v[notes], torch.long),
            (n[notes], torch.float32),
            ([g.choice for g in selected], torch.long),
        )
    ]
    # Keep the matrix shapes fixed so inserting an unrelated mark cannot switch
    # the backend between vector and matrix kernels and perturb an existing one.
    block = 32
    count = len(selected)
    pad = (-count) % block
    if pad:
        params = [torch.cat((z, z[:1].expand(pad, *z.shape[1:]))) for z in params]
    output = [model(*(z[i : i + block] for z in params)) for i in range(0, count, block)]
    y = torch.cat(output)[:count].cpu().numpy()
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite gesture")
    for a, b, ix, w in zip(anchors, y, ids, ramps, strict=True):
        use = w > 0.0
        result[ix[use]] = timbre.normalize(x[ix[use]] + w[use, None] * (b - a))
    return result
