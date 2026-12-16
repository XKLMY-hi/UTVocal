"""Map a small collection of measured vowels onto a Japanese score prior.

The frequency grid is absolute. All transforms act on envelope shapes alone.
Pitch edits, phase, total gain and voicing state are deliberately out of scope.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np

from . import acoustic, analysis_v2 as ac
from .articulation import Mora, NUCLEI
from .bank_timbre import Reference
from .dsp import HOP
from .timbre import centered
from .vowel_prior import VOWELS


FORMAT = "utvocal.vowel_profile.v1"
FREQ = np.asarray(ac.KNOTS, dtype=float)
GRID = np.exp2(np.arange(-48, 97, dtype=float)/100)
PRIOR = .005
LOCAL = .8
GLOBAL = .6


def warp(x, stretch):
    """Resample a last-axis log envelope. Hold the endpoints outside the measured band."""
    a = centered(x)
    scale = np.asarray(stretch, dtype=float)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("A frequency stretch must be positive")
    ix = FREQ/scale[..., None]
    j = np.searchsorted(FREQ, ix).clip(1, len(FREQ)-1)
    t = ((ix-FREQ[j-1])/(FREQ[j]-FREQ[j-1])).clip(0., 1.)
    return centered(a[..., j-1]*(1-t)+a[..., j]*t)


def estimate(observed, expected, *, method="warp"):
    """Fit only the provided pairs. No imputation or query inputs in the estimator."""
    measured, source = centered(observed), centered(expected)
    if (measured.shape != source.shape or measured.ndim != 2 or not 1 <= len(source) <= len(VOWELS)
            or method not in ("warp", "additive")):
        raise ValueError("Use one to five paired vowel envelopes")
    stretch = contrast = 1.
    if method == "warp":
        candidates = warp(source, GRID)  # vowel, scale, frequency
        cross = np.mean(candidates*measured[:, None], axis=(0, 2))
        power = np.mean(candidates*candidates, axis=(0, 2))
        gain = ((cross+PRIOR)/(power+PRIOR)).clip(.5, 2.5)
        mismatch = abs(candidates*gain[None, :, None]-measured[:, None]).mean((0, 2))
        choice = np.argmin(mismatch+.025*abs(np.log2(GRID)))
        stretch, contrast = float(GRID[choice]), float(gain[choice])
    return stretch, contrast, measured-contrast*warp(source, stretch)


def prototype(voice, midi, vowel):
    """A 400 ms isolated written vowel at a matched pitch, with 200 ms rests."""
    note = Mora(9600, 28800, int(round(midi)), "", vowel)
    marks = voice.timing.predict([note])
    p = acoustic.design([note], marks, 38400, tuner=voice.tuner)
    start = note.start//HOP+24
    return centered(voice.predict(p)[start:start+16, ac.ENV].mean(0))


def choose_method(refs, base, prior):
    """Hold out one available vowel at a time, without ever seeing a query.

    Prefer the smaller correction unless fitting a shared frequency warp
    saves more than one estimated standard error of the paired differences.
    Folds overlap. This is a complexity penalty, not a significance test.
    """
    from .singer_prior import SingerPrior
    n = len(refs)
    x = np.asarray(base, dtype=float)
    if (not isinstance(prior, SingerPrior) or not 1 <= n <= len(VOWELS)
            or len({ref.vowel for ref in refs}) != n or len({ref.source for ref in refs}) != n
            or x.shape != (n, len(FREQ)) or not np.isfinite(x).all()):
        raise ValueError("Adaptive calibration requires independent paired vowels and a singer prior")
    if n < 3:
        return "scalar", {}
    measured = centered(np.stack([r.envelope for r in refs]))
    errors = {}
    for method, weight in (("scalar", prior.gains[0, n-2, 0]), ("warp", GLOBAL)):
        values = []
        for i in range(n):
            keep = np.arange(n) != i
            stretch, gain, shift = estimate(measured[keep], x[keep],
                                            method="additive" if method == "scalar" else "warp")
            pred = gain*warp(x[i], stretch)+weight*shift.mean(0)
            shape = centered(np.maximum(pred-pred.max(), -ac.LOG_SPAN/5))
            values.append(float(abs(shape-measured[i]).mean()*100./np.log(10.)))
        errors[method] = values
    diff = np.subtract(errors["scalar"], errors["warp"])
    method = "warp" if diff.mean() > diff.std(ddof=1)/np.sqrt(n) else "scalar"
    return method, errors


def _fingerprint(x):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{64}", x))


def apply_shape(prediction, before, target):
    """Apply one correction after combining any register-specific estimates."""
    plan = prediction.plan
    out = prediction.controls.copy()
    if target.shape != before.shape or before.shape != out[:, ac.ENV].shape or not np.isfinite(target).all():
        raise ValueError("Expected an envelope for every score frame")
    # Smooth corrections across note changes over 35 ms. No temporal
    # filtering of pitch, total gain or any of the noise controls.
    delta = (target-before)*(plan.on & ~plan.consonant)[:, None]
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(delta, ((3, 3), (0, 0))), 7, axis=0)
    smooth = windows @ (np.array([1., 2., 3., 4., 3., 2., 1.])/16.)
    selected = plan.on & (out[:, ac.ACTIVE] > .5)
    env = (before+smooth)[selected]
    out[selected, ac.ENV] = np.maximum(env-env.max(axis=-1, keepdims=True), -ac.LOG_SPAN/5)
    return replace(prediction, controls=out)


@dataclass(frozen=True)
class Profile:
    models: tuple[str, str]
    sources: tuple[tuple[str, str], ...]
    stretch: float
    contrast: float
    shifts: np.ndarray

    def __post_init__(self):
        labels, hashes = zip(*self.sources) if self.sources else ((), ())
        if (not 1 <= len(labels) <= 5 or len(set(labels)) != len(labels)
                or not set(labels).issubset(VOWELS) or len(set(hashes)) != len(hashes)
                or len(self.models) != 2 or not all(_fingerprint(x) for x in (*self.models, *hashes))
                or not GRID[0] <= self.stretch <= GRID[-1] or not .5 <= self.contrast <= 2.5
                or self.shifts.shape != (len(NUCLEI), len(FREQ)) or not np.isfinite(self.shifts).all()
                or np.max(np.abs(self.shifts)) > 8.):
            raise ValueError("Invalid vowel profile")
        self.shifts.setflags(write=False)

    @classmethod
    def fit(cls, voice, references, *, method="warp", prior=None):
        refs = tuple(references)
        if (not refs or not all(isinstance(v, Reference) for v in refs)
                or len({r.vowel for r in refs}) != len(refs)
                or len({r.source for r in refs}) != len(refs)):
            raise ValueError("Each reference must be an independent labeled vowel")
        base = np.stack([prototype(voice, v.midi, v.vowel) for v in refs])
        return cls.from_pairs(voice.models, refs, base, method=method, prior=prior)

    @classmethod
    def from_pairs(cls, models, refs, base, *, method="warp", prior=None):
        """Reuse already computed isolated model responses for leave-one-out audits."""
        if method == "adaptive":
            method, _ = choose_method(refs, base, prior)
            if method == "warp":
                prior = None
        if method == "scalar":
            from .singer_prior import SingerPrior
            if not isinstance(prior, SingerPrior):
                raise ValueError("Scalar calibration requires a singer prior")
        elif prior is not None:
            raise ValueError("A singer prior is only used for scalar calibration")
        stretch, gain, residual = estimate(np.stack([v.envelope for v in refs]), base,
                                           method="additive" if method == "scalar" else method)
        global_bias = GLOBAL*residual.mean(0)
        shifts = np.tile(global_bias, (len(NUCLEI), 1))
        if method == "scalar":
            observed = {r.vowel:d for r, d in zip(refs, residual, strict=True)}
            avg = residual.mean(0)
            for vowel in VOWELS:
                shared, local = prior.gains[int(vowel in observed), len(refs)-1]
                shifts[NUCLEI.index(vowel)] = shared*avg+local*observed.get(vowel, 0.)
        else:
            for ref, local in zip(refs, residual, strict=True):
                shifts[NUCLEI.index(ref.vowel)] += LOCAL*(local-global_bias)
        return cls(models, tuple((r.vowel, r.source) for r in refs), stretch, gain, shifts)

    def apply(self, voice, prediction):
        """Return a new prediction. The original is reusable for A/B and other voices."""
        if voice.models != self.models:
            raise ValueError("Vowel profile was calibrated against different acoustic priors")
        before = centered(prediction.controls[:, ac.ENV])
        return apply_shape(prediction, before, self.shape(before, prediction.plan.vowels))

    def shape(self, before, vowels):
        return self.contrast*warp(before, self.stretch)+self.shifts[vowels]

    def state(self):
        return dict(format=FORMAT, models=self.models, sources=self.sources, stretch=self.stretch,
                    contrast=self.contrast, shifts=self.shifts.tolist())

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as f:
            json.dump(self.state(), f, allow_nan=False)

    @classmethod
    def load(cls, path: Path):
        return cls.from_state(json.loads(path.read_text(encoding="utf8")))

    @classmethod
    def from_state(cls, state):
        try:
            if state["format"] != FORMAT:
                raise ValueError("Unsupported vowel profile format")
            return cls(tuple(state["models"]), tuple(tuple(s) for s in state["sources"]),
                       float(state["stretch"]), float(state["contrast"]),
                       np.asarray(state["shifts"], dtype=float))
        except (TypeError, KeyError, OverflowError) as error:
            raise ValueError("Malformed vowel profile") from error
