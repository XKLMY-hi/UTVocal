"""Note-domain performance planner with editable continuous trajectories.

The only musical inputs are score events and onset classes. Durations, direction,
phonetics and phrase position control the learned transition between two notes.
Distances are in seconds, output pitch is in absolute cents relative to A4.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

SR, HOP = 48000, 240
CONTEXT = 3
FEATURES = 6 + (2 * CONTEXT + 1) * 9
FORMAT = "utvocal.gen2.performer.v1"


@dataclass(frozen=True)
class ScoreGrid:
    features: np.ndarray
    neighbors: np.ndarray
    duration: np.ndarray
    cents: np.ndarray
    index: np.ndarray
    age: np.ndarray
    active: np.ndarray


def clock(events, samples, lead=0):
    """Rows are start, stop (48 kHz), MIDI key and written onset class 0..4."""
    score = np.asarray(events)
    if (
        score.ndim != 2
        or score.shape[1] != 4
        or not len(score)
        or not np.issubdtype(score.dtype, np.integer)
        or type(samples) is not int
        or type(lead) is not int
        or samples <= 0
        or lead < 0
    ):
        raise ValueError("Expected a nonempty score and an integral timeline")
    a, b, key, onset = score.astype(np.int64).T
    if (
        a[0] < 0
        or b[-1] > samples
        or (a >= b).any()
        or (a[1:] < b[:-1]).any()
        or not np.isin(key, range(128)).all()
        or not np.isin(onset, range(5)).all()
    ):
        raise ValueError("Overlapping notes or invalid pitch, onset or bounds")
    i = np.arange(len(a))
    joined = a[1:] == b[:-1]
    first = np.maximum.accumulate(np.where(np.r_[False, joined], 0, i))
    last = np.minimum.accumulate(np.where(np.r_[joined, False], i[-1], i)[::-1])[::-1]
    dur = (b - a) / SR
    span = (b[last] - a[first]) / SR
    elapsed = (a - a[first]) / SR
    cols = [
        np.tanh(span / 3.0),
        np.tanh(elapsed / 2.0),
        np.tanh((span - elapsed - dur) / 2.0),
        (elapsed + 0.5 * dur) / span,
        i == first,
        i == last,
    ]
    # No absolute key feature. Transposing the score leaves every action unchanged.
    for offset in range(-CONTEXT, CONTEXT + 1):
        p = (i + offset).clip(first, last)
        present = p == i + offset
        d = ((key[p] - key) / 6.0).clip(-2.0, 2.0)
        cols.extend(
            (
                present,
                d * present,
                abs(d) * present,
                np.log(dur[p].clip(0.035, 4.0) / 0.35) * present,
            )
        )
        cols.extend(((onset[p] == j) & present for j in range(5)))
    x = np.column_stack(cols).astype(np.float32)
    assert x.shape == (len(score), FEATURES)
    neighbors = np.column_stack((np.maximum(i - 1, first), i, np.minimum(i + 1, last)))
    t = (np.arange((samples + lead + HOP - 1) // HOP) + 0.5) * HOP - lead
    j = np.maximum(0, np.searchsorted(a, t, side="right") - 1)
    on = (t >= a[j]) & (t < b[j])
    age = ((t - a[j]) / SR).clip(0.0, dur[j])
    return ScoreGrid(
        x, neighbors, dur.astype("f"), ((key - 69) * 100).astype("f"), j, age.astype("f"), on
    )


class Planner(nn.Module):
    """Per-note join, pitch path, intensity and optional oscillation controls."""

    def __init__(self, width=64, dropout=0.18):
        super().__init__()
        if type(width) is not int or not 8 <= width <= 512 or not 0 <= dropout < 1:
            raise ValueError("Invalid planner dimensions")
        self.width = width
        self.body = nn.Sequential(
            nn.Linear(FEATURES, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.head = nn.Linear(width, 15)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.body(x))

    @staticmethod
    def trajectories(actions, neighbors, duration, cents, index, age):
        """Sample the learned score path at arbitrary frame centers. No audio input."""
        prev, here, follow = neighbors[index].unbind(-1)
        length = duration[here]
        left = length - age
        # Each join is parameterized once (by the entering note). Both sides
        # sample the same function. Separate widths allow anticipating a beat.
        before, after = (0.006 + 0.30 * torch.sigmoid(actions[:, :2] - 1.0)).unbind(-1)
        before = torch.minimum(before, duration[neighbors[:, 0]] * 0.49)
        after = torch.minimum(after, duration * 0.49)

        def smooth(z):
            z = z.clamp(0.0, 1.0)
            return z * z * (3.0 - 2.0 * z)

        a = (1.0 - smooth((age + before[here]) / (before[here] + after[here]))) * (prev != here)
        b = smooth((before[follow] - left) / (before[follow] + after[follow])) * (follow != here)
        # The center and attack/release terms are learned without an absolute
        # pitch correction cap. Blend the endpoint values over the same join.
        h = actions[here]
        u = age / length

        def edge(t):
            return torch.exp(-t / 0.06)

        q = h[:, 2] + h[:, 3] * edge(age) + h[:, 4] * edge(left) + h[:, 5] * (2.0 * u - 1.0)
        q = q + h[:, 6] * (4.0 * u * (1.0 - u))
        start = actions[:, 2] + actions[:, 3] + actions[:, 4] * edge(duration) - actions[:, 5]
        stop = actions[:, 2] + actions[:, 3] * edge(duration) + actions[:, 4] + actions[:, 5]
        middle = (cents[here] + 100.0 * q) * (1.0 - a - b)
        middle = (
            middle
            + (cents[prev] + 100.0 * stop[prev]) * a
            + (cents[follow] + 100.0 * start[follow]) * b
        )
        intensity = 6.0 * (h[:, 7] + h[:, 8] * (2.0 * u - 1.0) + h[:, 9] * 4.0 * u * (1.0 - u))
        # Learn the gate separately from depth. Start and end are continuous
        # fractions within the note, with a short ramp on either side.
        begin = 0.72 * torch.sigmoid(h[:, 12] - 1.0) * length
        end = length - 0.26 * torch.sigmoid(h[:, 13] - 1.0) * length
        ramp = torch.minimum(length * 0.13, length.new_tensor(0.08))
        envelope = smooth((age - begin) / ramp) * smooth((end - age) / ramp)
        depth = 120.0 * torch.sigmoid(h[:, 11] - 0.55) * envelope
        hz = 3.5 + 5.0 * torch.sigmoid(h[:, 14] - 0.3)
        return middle, intensity, h[:, 10], depth, hz


@dataclass(frozen=True)
class Performance:
    pitch: np.ndarray
    center: np.ndarray
    db: np.ndarray
    active: np.ndarray
    probability: np.ndarray
    depth: np.ndarray
    rate: np.ndarray

    def edit(self, pitch, lock):
        """Replace only the specified frames without rerunning the planner."""
        p, mask = np.asarray(pitch), np.asarray(lock)
        if (
            p.shape != self.pitch.shape
            or mask.shape != p.shape
            or mask.dtype != bool
            or not np.isfinite(p).all()
            or (mask & ~self.active).any()
            or (p[mask] < -6900.0).any()
            or (p[mask] > 5800.0).any()
        ):
            raise ValueError("Invalid edit or lock outside the written notes")
        return np.where(mask, p, self.pitch)


def _limit_steps(values, active, maximum=95.0):
    """Midpoint of the two slope envelopes on each connected region.

    Leave legal curves bit-identical. Never propagate a change across silence.
    This safety limit applies to generated proposals, before the host edits them.
    """
    bad = (np.abs(np.diff(values)) > maximum) & active[1:] & active[:-1]
    if not np.any(bad):
        return values
    result = values.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for a, b in edges.reshape(-1, 2):
        if not bad[a : b - 1].any():
            continue
        ramp = np.arange(b - a, dtype=float) * maximum

        def minorant(y):
            left = np.minimum.accumulate(y - ramp) + ramp
            right = np.minimum.accumulate((y + ramp)[::-1])[::-1] - ramp
            return np.minimum(left, right)

        z = values[a:b].astype(float)
        result[a:b] = 0.5 * (minorant(z) - minorant(-z))
    return result


def select_holds(
    probability, duration, first, *, vibrato=None, preference=0.5, density=None, scope="phrase"
):
    """Select vibrato before rendering, including across separately rendered phrases.

    The host can concatenate per-note probabilities, durations in seconds and
    phrase-start flags, then split the returned boolean mask at its own boundaries.
    Pinned choices are outside the automatic budget. Scores with many isolated
    sustains can round once across the whole score to avoid rounding every
    half-vote up. Within a phrase the strongest candidates always win first.
    """
    p, d, start = np.asarray(probability, float), np.asarray(duration, float), np.asarray(first)
    choice = np.full(p.shape, -1) if vibrato is None else np.asarray(vibrato)
    if (
        p.ndim != 1
        or not len(p)
        or p.shape != d.shape
        or start.shape != p.shape
        or start.dtype != bool
        or not start[0]
        or choice.shape != p.shape
        or not np.isin(choice, [-1, 0, 1]).all()
        or not (d > 0.0).all()
        or not np.isfinite(d).all()
        or not ((p >= 0.0) & (p <= 1.0)).all()
        or not 0.0 <= preference <= 1.0
        or scope not in ("phrase", "score")
        or (density is not None and not 0.0 <= density <= 1.0)
    ):
        raise ValueError("Invalid hold controls or phrase boundaries")
    use = p > 1.0 - preference
    if density is None:
        return np.where(choice == -1, use, choice == 1)
    auto = (choice == -1) & (d >= 0.50)
    use &= auto
    starts = np.flatnonzero(start)
    priority = np.zeros(len(use))
    for lo, hi in zip(starts, np.r_[starts[1:], len(use)], strict=True):
        count = np.count_nonzero(auto[lo:hi])
        candidates = lo + np.flatnonzero(use[lo:hi])
        rank = candidates[np.argsort(-p[candidates], kind="stable")]
        if scope == "phrase":
            use[rank[int(np.floor(count * density + 0.5)) :]] = False
        elif len(rank):
            priority[rank] = (np.arange(len(rank)) + 0.5) / count
    if scope == "score":
        k = int(np.floor(np.count_nonzero(auto) * density + 0.5))
        ids = np.flatnonzero(use)
        order = np.lexsort((ids, -p[ids], priority[ids]))
        use[ids[order[k:]]] = False
    return np.where(choice == -1, use, choice == 1)


@torch.inference_mode()
def perform(
    model,
    grid,
    *,
    preference=0.5,
    vibrato=None,
    amount=0.78,
    density=None,
    scope="phrase",
    motion=None,
    cadence="release",
    windows=None,
):
    """Decode a score without acoustic input or a reference pitch track.

    Individual overrides use -1 auto, 0 straight, 1 vibrato. Amount controls
    depth, preference controls the gate and density limits automatic use per
    phrase or score. Optional windows are fractions of the written note. They can
    restrict vibrato to a late sustain. Motion optionally supplies typical depth
    in cents, Hz and confidence for automatic gestures. A hand edit comes last.
    """
    if model.training:
        raise ValueError("Set the planner to evaluation mode")
    if (
        not isinstance(grid, ScoreGrid)
        or not 0.0 <= preference <= 1.0
        or not 0.0 <= amount <= 2.0
        or cadence not in ("attack", "release")
    ):
        raise ValueError("Invalid score or performance preference")
    device = next(model.parameters()).device
    values = [
        torch.as_tensor(x, device=device)
        for x in (grid.features, grid.neighbors, grid.duration, grid.cents, grid.index, grid.age)
    ]
    actions = model(values[0])
    center, db, _, depth, rate = [x.cpu().numpy() for x in model.trajectories(actions, *values[1:])]
    probability = actions[:, 10].sigmoid().cpu().numpy()
    choice = np.full(len(actions), -1) if vibrato is None else np.asarray(vibrato)
    if choice.shape != probability.shape or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Expected one vibrato choice per note")
    first = grid.neighbors[:, 0] == grid.neighbors[:, 1]
    use = select_holds(
        probability,
        grid.duration,
        first,
        vibrato=choice,
        preference=preference,
        density=density,
        scope=scope,
    )
    length = grid.duration[grid.index]
    # A short automatic hold rarely has space for several complete cycles.
    room = np.clip((length - 0.35) / 0.25, 0.0, 1.0)
    room = np.where(choice[grid.index] == 1, 1.0, room)
    if motion is not None:
        hint = np.asarray(motion, float)
        if (
            hint.shape != (3,)
            or not 0.0 < hint[0] <= 150.0
            or not 3.5 <= hint[1] <= 8.5
            or not 0.0 <= hint[2] <= 1.0
        ):
            raise ValueError("Expected depth, rate and confidence")
        peak, hz, confidence = hint
        auto = (choice[grid.index] == -1) & grid.active & use[grid.index]
        if auto.any() and confidence > 0.0:
            maxima = np.zeros(len(actions))
            np.maximum.at(maxima, grid.index[auto], depth[auto])
            typical = np.median(maxima[maxima > 0.0]) if maxima.any() else 0.0
            if typical > 0.0:
                scale = np.clip(peak / (0.78 * typical), 0.5, 1.5)
                depth[auto] *= 1.0 + confidence * (scale - 1.0)
                rate[auto] += confidence * (hz - rate[auto])
    depth = depth * use[grid.index] * grid.active * amount * room

    def taper(t):
        x = np.clip(t, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    # Keep the automatic oscillation out of the consonant and pitch pickup.
    ramp = taper((grid.age - 0.09) / 0.10)
    depth *= np.where(choice[grid.index] == 1, 1.0, ramp)
    if windows is not None:
        span = np.asarray(windows, dtype=float)
        if (
            span.shape != (len(actions), 2)
            or not np.isfinite(span).all()
            or span.min() < 0.0
            or span.max() > 1.0
            or np.any(span[:, 1] <= span[:, 0])
        ):
            raise ValueError("Expected one nonempty interval inside each note")
        start, stop = span[grid.index].T * length
        fade = np.minimum(0.045, (stop - start) * 0.25)
        depth *= taper((grid.age - start) / fade) * taper((stop - grid.age) / fade)
    if cadence == "release":
        carrier = np.cos(2.0 * math.pi * (grid.age - length) * rate)
    else:
        carrier = np.sin(2.0 * math.pi * grid.age * rate)
    change = depth * carrier
    # Remove accidental detuning without changing endpoints or the silence mask.
    mass = np.bincount(grid.index, depth, minlength=len(actions))
    shift = np.bincount(grid.index, change, minlength=len(actions)) / mass.clip(1.0e-6)
    change -= depth * shift[grid.index]
    center = _limit_steps(center.clip(-6900.0, 5800.0), grid.active)
    pitch = _limit_steps((center + change).clip(-6900.0, 5800.0), grid.active)
    if not all(np.isfinite(v).all() for v in (pitch, db, probability, depth, rate)):
        raise ValueError("Nonfinite performance")
    return Performance(
        pitch,
        center,
        np.where(grid.active, db.clip(-12.0, 12.0), 0.0),
        grid.active.copy(),
        probability,
        depth,
        rate,
    )
