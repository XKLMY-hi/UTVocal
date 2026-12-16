"""Keep a sustained vowel's identity without flattening within-vowel changes.

At the host's precomputation stage observe the mean *predicted* correction
on a given vowel. Subtract its constant part with a short edge ramp. This
needs the rest of the vowel, but no future waveform or measured performance.
"""
import numpy as np

from .. import analysis_v2 as ac
from . import anchor, sequence as seq, tract as tr


def boundaries(script):
    """Detect note/phone changes including two adjacent identical vowels."""
    state = script.state
    ratio = script.features[:, 0]
    if (state.ndim != 1 or not len(state) or len(ratio) != len(state)
            or script.midi.shape != state.shape or not np.isfinite(ratio).all()):
        raise ValueError("Invalid phrase clock")
    new = ((state[1:] != state[:-1]) | (script.midi[1:] != script.midi[:-1])
           | ((ratio[1:] <= ratio[:-1]) & script.vowels[1:]))
    return np.r_[0, np.flatnonzero(new)+1, len(state)]


def adjust(controls, script, bank, amount, *, ramp=.020):
    if (controls.shape != (len(script.tokens), ac.CHANNELS) or not np.isfinite(controls).all()
            or not np.issubdtype(controls.dtype, np.floating) or not 0. <= amount <= 1.):
        raise ValueError("Invalid trajectory or correction strength")
    result = controls.copy()
    if not amount:
        return result
    edges = boundaries(script)
    starts = edges[:-1]
    keep = script.vowels[starts]
    if not keep.any():
        return result
    # Estimate the sustained offset predominantly around vowel centers.
    # Short vowels with no clear plateau receive a smaller correction.
    position = script.features[:, 0].astype(float)
    focus = anchor.coverage(script, .050).astype(float)*(4.*position*(1.-position))
    weight = np.add.reduceat(focus, starts)
    total = np.add.reduceat(controls[:, ac.ENV]*focus[:, None], starts, axis=0)
    selected = starts[keep]
    reference = bank.vowels[script.midi[selected], script.state[selected]-seq.FIRST]
    mean = total[keep]/np.maximum(weight[keep, None], 1.e-8)
    constant = tr.zero_gain(mean-anchor.bounded(reference))
    strength = np.minimum(1., weight[keep]/4.)
    deltas = np.zeros_like(total)
    deltas[keep] = constant*(strength*amount)[:, None]
    shift = np.repeat(deltas, np.diff(edges), axis=0)
    profile = anchor.coverage(script, ramp)
    ids = script.vowels
    x = controls[ids, ac.ENV]-profile[ids, None]*shift[ids]
    result[ids, ac.ENV] = anchor.bounded(x)
    return result
