"""Separate sustained reference shape from learned pronunciation in a vowel.

All controls other than the 32-point envelope are preserved. Optional
bias correction estimates the model's steady-vowel tendency with a fixed
symbolic context that does not depend on the query song.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .. import analysis_v2 as ac
from ..dsp import HOP
from . import sequence as seq, tract as tr, acoustics as ja
from .recordings import Phone


def coverage(sequence, ramp=.050):
    """Continuous weight on the interior of a vowel, in its own time scale."""
    if not np.isfinite(ramp) or not .005 <= ramp <= .120:
        raise ValueError("Use a ramp between 5 ms and 120 ms")
    # Two encoded boundary distances remain accurate up to 120 ms and
    # include fractional frame boundaries, even on multi-second holds.
    x = sequence.features
    if x.shape != (len(sequence.state), seq.FEATURES) or not np.isfinite(x).all():
        raise ValueError("Invalid sequence grid")
    left, right = x[:, 7]*.12, x[:, 18]*.12
    distance = np.minimum(left, right)
    z = np.where(sequence.vowels, np.clip(distance/ramp, 0., 1.), 0.)
    return z*z*(3.-2.*z)


def bounded(x):
    return np.maximum(x-x.max(axis=-1, keepdims=True), -ac.LOG_SPAN/5)


def blend(controls, sequence, bank, fraction, *, ramp=.050):
    """Anchor the stable component towards the analytic observation at the target note."""
    if (not 0. <= fraction <= 1. or controls.shape != (len(sequence.tokens), ac.CHANNELS)
            or not np.isfinite(controls).all()):
        raise ValueError("Invalid anchoring blend")
    y = controls.copy()
    if not fraction:
        return y
    ids = sequence.vowels
    mix = coverage(sequence, ramp)[ids, None]*fraction
    anchor = bank.vowels[sequence.midi[ids], sequence.state[ids]-seq.FIRST]
    x = y[ids, ac.ENV]
    y[ids, ac.ENV] = bounded(x+mix*(bounded(anchor)-x))
    return y


@dataclass(frozen=True)
class Bias:
    shift: np.ndarray

    def __post_init__(self):
        if self.shift.shape != (128, tr.K, tr.N) or not np.isfinite(self.shift).all():
            raise ValueError("Invalid vowel offset")

    @classmethod
    @torch.inference_mode()
    def estimate(cls, prior, bank, chunk=96):
        if (prior.model.training or prior.model.mode == "bare" or not isinstance(bank, ja.Bank)
                or type(chunk) is not int or not 1 <= chunk <= 512):
            raise ValueError("Use a frozen reference model")
        n = 64
        examples = [seq.encode((Phone(s, 0, n*HOP),), [60], n) for s in tr.VOWELS]
        notes = np.repeat(np.arange(36, 85), tr.K)
        vowels = np.tile(np.arange(tr.K), len(notes)//tr.K)
        tokens = np.stack([r.tokens for r in examples])
        shape = np.asarray([r.features for r in examples])
        pieces = []
        for i in range(0, len(notes), chunk):
            j = slice(i, i+chunk)
            m, v = notes[j], vowels[j]
            args = (tokens[v], shape[v], np.repeat(m[:, None], n, axis=1),
                    np.repeat(bank.delta[m, v][:, None], n, axis=1))
            y = prior.model(*(torch.as_tensor(a, device=prior.device) for a in args))
            pieces.append(y[:, 24:40, ja.SHAPE].mean(1).cpu().numpy())
        delta = np.concatenate(pieces).reshape(-1, tr.K, tr.N)*ja.SCALE[ja.SHAPE]
        return cls(delta[np.clip(np.arange(128), 36, 84)-36])

    def apply(self, controls, sequence, fraction=1., *, ramp=.050):
        if (not 0. <= fraction <= 1. or controls.shape != (len(sequence.tokens), ac.CHANNELS)
                or not np.isfinite(controls).all()):
            raise ValueError("Invalid bias adjustment")
        y = controls.copy()
        if not fraction:
            return y
        ids = sequence.vowels
        amount = coverage(sequence, ramp)[ids, None]*fraction
        delta = self.shift[sequence.midi[ids], sequence.state[ids]-seq.FIRST]
        y[ids, ac.ENV] = bounded(y[ids, ac.ENV]-amount*delta)
        return y
