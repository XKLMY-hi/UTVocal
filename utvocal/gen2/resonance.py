"""Optional stabilization of spectral changes in sustained vowel interiors.

The singer is evaluated at the current phonetic coordinates and voice mix.
Only the log envelope and relative band powers can change. The caller retains
the original timing, pitch, intensity, voicing decisions and expression lane.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import timbre

# Frequency coordinates of the portable envelope, in hertz.
KNOTS = tuple(range(125, 2751, 125)) + (
    2950,
    3150,
    3350,
    3550,
    3800,
    4100,
    4500,
    5000,
    5600,
    6400,
)


def directions():
    """Return row-vector operators for log-frequency motion and local shape.

    A smoothed derivative gives the direction of a small frequency scaling.
    Remove constant gain and linear tilt from both operators inside a tapered
    passband. A flat envelope has no preferred direction.
    """
    f = np.asarray(KNOTS, dtype=np.float64)
    x = np.log(f)
    scale = 0.040 * f + 64.0
    smooth = np.exp(-0.5 * ((f[None, :] - f[:, None]) / scale[:, None]) ** 2)
    smooth /= smooth.sum(axis=1, keepdims=True)
    change = -np.gradient(smooth, x, axis=0)
    w = np.clip((f - 620) / 410, 0, 1) * np.clip((6100 - f) / 1150, 0, 1)
    c = np.column_stack((np.ones_like(f), x - x.mean()))
    detrend = np.eye(len(f)) - c @ np.linalg.solve((c.T * w) @ c, c.T * w)
    proj = w[:, None] * detrend
    return (proj @ change).T, proj.T


def _ramp(x):
    u = x.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def sustain_gate(score, first_vowel):
    """Use the five oral vowel activations and elapsed / remaining time.

    Expects the singing grid with live and consonant flags first and the last
    five columns containing age and time to release (in units of 150 ms),
    level, unvoiced onset and articulation gate.
    """
    end = first_vowel + len(timbre.VOWELS)
    if score.ndim != 3 or first_vowel < 2 or end > score.shape[-1] - 5:
        raise ValueError("The vowel slice overlaps flags or timing fields")
    return (
        score[..., :1]
        * (1.0 - score[..., 1:2])
        * score[..., first_vowel:end].sum(-1, True)
        * _ramp((score[..., -5:-4] * 0.15 - 0.025) / 0.070)
        * _ramp((score[..., -4:-3] * 0.15 - 0.010) / 0.042)
    ).clamp(0.0, 1.0)


class StabilizedSinging(nn.Module):
    """Wrap a score model with adjustable, zero-by-default spectral damping."""

    def __init__(self, base, first_vowel, *, displacement=0.0, shape=0.0, band=0.0):
        super().__init__()
        if type(first_vowel) is not int or first_vowel < 2:
            raise ValueError("Expected the first oral vowel column")
        if (
            not all(0.0 <= k <= 1.0 for k in (displacement, shape, band))
            or displacement + shape > 1.0
        ):
            raise ValueError("Invalid spectral damping")
        self.base = base
        self.first_vowel = first_vowel
        self.displacement = float(displacement)
        self.shape = float(shape)
        self.band = float(band)
        d, p = directions()
        self.register_buffer("derivative", torch.as_tensor(d).to(base.prior))
        self.register_buffer("project", torch.as_tensor(p).to(base.prior))
        self.train(base.training)

    @property
    def prior(self):
        return self.base.prior

    def forward(self, score, coordinates, adapters, shares=None, *, articulation=None):
        y = self.base(score, coordinates, adapters, shares, articulation=articulation)
        if self.displacement == self.shape == self.band == 0:
            return y
        core = sustain_gate(score, self.first_vowel)
        if shares is None:
            identity = torch.bmm(coordinates, adapters)
        else:
            identity = sum(
                torch.bmm(coordinates, a) * w.unsqueeze(-1)
                for a, w in zip(adapters.unbind(1), shares.unbind(2), strict=True)
            )
        static = coordinates @ self.prior + identity
        env, power = y[..., 2:34], y[..., 34:46]
        if self.displacement or self.shape:
            anchor = static[..., :32] - static[..., :32].mean(-1, True)
            err = env - anchor
            tangent = anchor @ self.derivative
            q = (err * tangent).sum(-1, True) / (
                (tangent * tangent).sum(-1, True) + 0.75
            )
            motion = (0.085 * torch.tanh(q / 0.085)) * tangent
            correction = self.displacement * motion + self.shape * (err @ self.project)
            env = env - core * (correction - correction.mean(-1, True))
        if self.band:
            ref = F.log_softmax(10 * static[..., 32:44], -1) * 0.1
            blend = torch.lerp(power, ref, core * self.band)
            power = torch.where(core > 0, F.log_softmax(10 * blend, -1) * 0.1, power)
        return torch.cat((y[..., :2], env, power, y[..., 46:]), -1)
