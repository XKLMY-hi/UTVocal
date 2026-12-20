"""Estimate how much register correction a voice needs from its own known layers."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import timbre
from .bank import Bank, Request


@dataclass(frozen=True)
class Trust:
    voice: str
    revision: str
    gains: tuple[float, float, float]
    layers: int
    clips: int

    def __post_init__(self):
        if (
            not isinstance(self.voice, str)
            or not self.voice
            or not self.revision
            or len(self.gains) != 3
            or any(not 0.0 <= g <= 1.0 for g in self.gains)
            or min(self.clips, self.layers) < 0
        ):
            raise ValueError("Invalid calibration")

    def project(self, baseline, estimate):
        g = np.repeat(self.gains, (32, 12, 4))
        return timbre.normalize(baseline + g * (estimate - baseline))


def _fit(baseline, estimate, observed, w):
    """Minimize weighted absolute error along the segment between two estimates."""
    diff = np.asarray(estimate, float) - baseline
    mass = np.abs(diff) * w[:, None]
    valid = mass > 1.0e-10
    if not valid.any():
        return 0.0
    # Every non-constant absolute deviation contributes one weighted breakpoint.
    points = (observed - baseline)[valid] / diff[valid]
    order = np.argsort(points)
    total = np.cumsum(mass[valid][order])
    return float(np.clip(points[order[np.searchsorted(total, 0.5 * total[-1])]], 0.0, 1.0))


def calibrate(bank, field, voice, *, min_clips=10):
    """Cross-fit independent register layers. Exclude entire recording groups.

    Use only the selected voice. Effort changes and vowel substitutions are
    outside this calibration, as are exact pins. Without at least two layers
    and enough independent examples, keep the uncalibrated model.
    """
    if not isinstance(bank, Bank) or type(min_clips) is not int or min_clips < 1:
        raise ValueError("A bank and a positive clip count are required")
    by_layer = defaultdict(list)
    for t in bank.takes.values():
        if t.voice == voice and t.layer is not None:
            by_layer[t.layer].append(t)
    if not any(t.voice == voice for t in bank.takes.values()):
        raise ValueError("Unknown voice")
    pairs, groups = [], []
    for layer, hidden in sorted(by_layer.items()):
        hold = {r.clip for r in hidden}
        pool = [
            t for k, items in by_layer.items() if k != layer for t in items if t.clip not in hold
        ]
        if not pool:
            continue
        source = Bank(pool)
        keys = {(t.syllable, t.context, t.effort) for t in pool}
        for take in hidden:
            if (take.syllable, take.context, take.effort) not in keys:
                continue
            req = Request(voice, take.syllable, take.pitch, take.effort or 0.0, take.context)
            ev = source.resolve(req)
            if any(source.takes[k].effort != take.effort for k in ev.ids):
                continue
            pairs.append((ev.features, take.spectrum))
            groups.append((layer, take.clip))
    counts = Counter(groups)
    layers = Counter(k for k, _ in counts)
    n = len({clip for _, clip in counts})
    if n < min_clips or len(layers) < 2:
        return Trust(voice, bank.revision, (1.0, 1.0, 1.0), len(layers), n)
    x, y = map(np.stack, zip(*pairs, strict=True))
    original = timbre.normalize(x[:, : timbre.DIM])
    predicted = timbre.predict(field, x)
    actual = timbre.normalize(y)
    w = np.array([1.0 / (counts[q] * layers[q[0]]) for q in groups])
    gains = tuple(
        _fit(original[:, i], predicted[:, i], actual[:, i], w)
        for i in (timbre.ENVELOPE, timbre.BANDS, timbre.FLATNESS)
    )
    return Trust(voice, bank.revision, gains, len(layers), n)


def predict(bank, field, requests, trust):
    """Scale register extrapolation only. Preserve pins and new effort requests."""
    req = tuple(requests)
    if (
        not isinstance(trust, Trust)
        or trust.revision != bank.revision
        or any(r.voice != trust.voice for r in req)
    ):
        raise ValueError("Use the calibration of the requested voice")
    out, rows = bank.predict(field, req)
    for i, (r, e) in enumerate(zip(req, rows, strict=True)):
        if (
            r.uid is not None
            or e.match == "vowel"
            or any((bank.takes[k].effort or 0.0) != r.effort for k in e.ids)
        ):
            continue
        out[i] = trust.project(e.features[: timbre.DIM], out[i])
    return out, rows
