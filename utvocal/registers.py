"""Pitch-dependent timbre from isolated vowel layers of a single voice.

The written note selects the register. An edited pitch curve never changes
the reference mix. Interpolate spectral corrections, never waveforms.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import analysis_v2 as ac, vowel_profile as vp
from .score import score_key
from .timbre import centered


FORMAT = "utvocal.register_profile.v1"


def weights(centers, midi, method="linear"):
    """Local interpolation with exact endpoints and no extrapolation."""
    x = np.asarray(centers, dtype=float)
    y = np.asarray(midi, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or not np.all(np.diff(x) > 0)
            or not all(t.size and np.isfinite(t).all() and t.min() >= 0 and t.max() <= 127
                       for t in (x, y))):
        raise ValueError("Use strictly increasing measured registers and valid MIDI notes")
    if method == "mean":
        return np.full(y.shape+(len(x),), 1./len(x))
    if method == "nearest":
        closest = abs(y[..., None]-x).argmin(-1, keepdims=True)
        return (np.arange(len(x)) == closest).astype(float)
    if method == "linear":
        j = np.clip(np.searchsorted(x, y), 1, len(x)-1)
        t = np.clip((y-x[j-1])/(x[j]-x[j-1]), 0., 1.)
        choices = np.arange(len(x))
        return (choices == j[..., None]-1)*(1-t[..., None])+(choices == j[..., None])*t[..., None]
    if method == "smooth":
        # Broad reference averaging for the ablation. Four semitones sigma.
        q = -.5*((y[..., None]-x)/4.)**2
        h = np.exp(q-q.max(-1, keepdims=True))
        return h/h.sum(-1, keepdims=True)
    raise ValueError("Unknown register mixture")


@dataclass(frozen=True)
class Registers:
    centers: tuple[float, ...]
    profiles: tuple[vp.Profile, ...]

    def __post_init__(self):
        if (len(self.profiles) != len(self.centers) or len(self.profiles) < 2
                or not all(isinstance(p, vp.Profile) for p in self.profiles)
                or len({p.models for p in self.profiles}) != 1):
            raise ValueError("Need two or more compatible measured layers")
        weights(self.centers, 60.)
        sources = [sha for p in self.profiles for _, sha in p.sources]
        if len(sources) != len(set(sources)):
            raise ValueError("A recording cannot represent more than one register")

    @classmethod
    def ordered(cls, pairs):
        ordered = sorted(pairs, key=lambda row:row[0])
        return cls(tuple(float(q) for q, _ in ordered), tuple(p for _, p in ordered))

    @classmethod
    def fit(cls, voice, groups, *, method="warp", prior=None):
        pairs = []
        for group in groups:
            refs = tuple(group)
            profile = vp.Profile.fit(voice, refs, method=method, prior=prior)
            pairs.append((np.median([ref.midi for ref in refs]), profile))
        return cls.ordered(pairs)

    @property
    def models(self):
        return self.profiles[0].models

    def apply(self, voice, prediction, score, *, method="linear"):
        if self.models != voice.models or prediction.score_sha256 != score_key(score):
            raise ValueError("Score or acoustic weights do not match the register profile")
        plan = prediction.plan
        by_note = weights(self.centers, [n.midi for n in score.notes], method)
        if plan.index.min() < 0 or plan.index.max() >= len(score.notes):
            raise ValueError("Score note index is out of range")
        before = centered(prediction.controls[:, ac.ENV])
        target = np.zeros_like(before)
        # Most frames use only two adjacent layers even in a large bank.
        for profile, w in zip(self.profiles, by_note[plan.index].T, strict=True):
            keep = w > 0
            if keep.any():
                target[keep] += w[keep, None]*profile.shape(before[keep], plan.vowels[keep])
        return vp.apply_shape(prediction, before, target)

    def save(self, path: Path):
        state = dict(format=FORMAT, centers=self.centers, layers=[p.state() for p in self.profiles])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as f:
            json.dump(state, f, allow_nan=False)


def load(path):
    """Load a single layer or a register bank. Never open any paths from JSON."""
    state = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(state, dict):
        raise ValueError("Invalid reference profile")
    if state.get("format") == vp.FORMAT:
        return vp.Profile.from_state(state)
    if state.get("format") != FORMAT:
        raise ValueError("Unknown reference format")
    try:
        if not isinstance(state["centers"], list) or not isinstance(state["layers"], list):
            raise ValueError("Invalid register list")
        return Registers(tuple(float(k) for k in state["centers"]),
                         tuple(vp.Profile.from_state(p) for p in state["layers"]))
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("Invalid register profile") from error


def adapt(profile, voice, prediction, score):
    if isinstance(profile, Registers):
        return profile.apply(voice, prediction, score)
    return profile.apply(voice, prediction)
