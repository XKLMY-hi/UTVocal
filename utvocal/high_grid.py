"""Experimental regularized log-spectrum projection onto available harmonics.

The lookup table contains only interpolation geometry. No reference audio,
singer ID, vowel label, measurement outcome or source pitch enters the solve.
"""

import math

import numpy as np
import torch

from .analysis_v2 import ENV, KNOTS
from .v2 import Carrier, interpolate


FIRST, LAST, STEP, COUNT = 400, 1200, 5, 16
RIDGE = {"project":1., "light":4., "tight":.2}


def interpolation(x, y):
    """Matrix taking values on x to linearly interpolated values on y."""
    return np.stack([np.interp(y, x, e) for e in np.eye(len(x))], axis=1)


def correction(hz, ridge):
    """Map 32 log samples to 16 offsets for the harmonic sampling rule."""
    if not FIRST <= hz <= LAST or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Bad target grid or regularization")
    harmonics = hz*np.arange(1, COUNT+1)
    knots = np.asarray(KNOTS)
    point = interpolation(knots, harmonics)
    restore = interpolation(harmonics, knots)
    # At high frequencies the noise branch and crossover affect the
    # remeasured response. Only optimize the low harmonic band.
    weight = np.clip((5400.-knots)/1200., 0., 1.)
    transposed = restore.T*weight[None, :]
    solve = np.linalg.solve(transposed@restore+ridge*np.eye(COUNT), transposed)
    return solve@(np.eye(len(knots))-restore@point)


def tables():
    grid = range(FIRST, LAST+1, STEP)
    matrix = [[correction(h, ridge) for h in grid] for ridge in RIDGE.values()]
    return torch.from_numpy(np.array(matrix, dtype=np.float32))


def projected(rule, table, initial, p, hz):
    """Interpolate smoothly in Hz and taper to the original rule at both limits."""
    lookup = table[tuple(RIDGE).index(rule)]
    pos = ((hz-FIRST)/STEP).clamp(0., len(lookup)-1.)
    i = pos.long().clamp_max(len(lookup)-2)
    left, right = lookup[i[..., 0]], lookup[i[..., 0]+1]
    a = torch.lerp(left, right, (pos-i).unsqueeze(-1))
    delta = torch.matmul(a, (p[..., ENV]*5).unsqueeze(-1)).squeeze(-1)
    limit = 9.*math.log(10)/20.
    z = torch.minimum((hz-410.)/160., (LAST-hz)/80.).clamp(0., 1.)
    alpha = z*z*(3.-2.*z)
    low = initial[..., :COUNT]+alpha*delta.clamp(-limit, limit)
    return torch.cat((low, initial[..., COUNT:]), -1)


class GridCarrier(Carrier):
    """Opt-in synthesis. The packet, harmonic phases and F0 clock stay unchanged."""

    def __init__(self, anchored=False, *, rule="point"):
        super().__init__(anchored)
        self.rule = rule
        self.register_buffer("projection_table", tables(), persistent=False)

    def _adjust(self, initial, p, hz):
        if self.rule in RIDGE:
            return projected(self.rule, self.projection_table, initial, p, hz)
        if self.rule in ("joint", "gentle"):
            fitted = projected("project", self.projection_table, initial, p, hz)
            env = p[..., ENV]*5
            freq = hz*self.orders[:COUNT]
            positions = torch.cat([freq+i*hz for i in (-.375, -.125, .125, .375)], -1)
            sampled = torch.stack(interpolate(env, self.knots, positions).chunk(4, -1), -1)
            power = torch.logsumexp(2.*sampled, -1)*.5-math.log(2.)
            z = torch.minimum((hz-410.)/160., (LAST-hz)/80.).clamp(0., 1.)
            low = initial[..., :COUNT]
            smooth = torch.lerp(low, power, z*z*(3.-2.*z))
            mixed = torch.lerp(smooth, fitted[..., :COUNT], .5 if self.rule == "joint" else .25)
            return torch.cat((mixed, initial[..., COUNT:]), -1)
        raise ValueError("Unknown projection mode")

    def profile(self, p, hz):
        initial = super().profile(p, hz)
        if self.rule == "point":
            return initial
        # Keep temporary matrix memory bounded even on full songs. No state
        # in this lookup crosses a frame boundary.
        if p.shape[1] <= 2048:
            return self._adjust(initial, p, hz)
        return torch.cat([self._adjust(a, b, c) for a, b, c in
                          zip(initial.split(2048, 1), p.split(2048, 1), hz.split(2048, 1), strict=True)], 1)

    def profile_stretched(self, p, hz, stretch):
        # The effective log-envelope sampling grid changes. The frequency
        # passed into the oscillator, phase tracking and lowpass does not.
        return self.profile(p, hz/stretch)


def configure(codec, mode):
    """Select before rendering. This does not require re-analysis of a bank."""
    from .runtime_v2 import V2Codec
    if mode == "limit":
        from .joint import energy
        energy.configure(codec, mode)
        return
    if mode == "point" and not isinstance(codec, V2Codec):
        return
    if (mode not in ("point", "project", "joint") or not isinstance(codec, V2Codec)
            or (mode != "point" and codec.mode == "material")):
        raise ValueError("High-register projection requires a pitched V2 codec")
    old = codec.model.carrier
    if mode == "point" and type(old) is Carrier:
        return
    new = Carrier(old.anchored) if mode == "point" else GridCarrier(old.anchored, rule=mode)
    new.load_state_dict(old.state_dict())
    codec.model.carrier = new.to(codec.device).eval()
