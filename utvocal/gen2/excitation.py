"""Bounded controls for the periodic and aperiodic sources of a neural source-filter synthesizer."""

import math

import torch
from torch import nn

DB = math.log(10.0) / 20.0


def _basis(centers, hz):
    x = torch.tensor(centers, dtype=torch.float32)
    i = torch.searchsorted(x, hz.contiguous()).clamp(1, len(x) - 1)
    rate = ((hz - x[i - 1]) / (x[i] - x[i - 1])).clamp(0.0, 1.0)
    identity = torch.eye(len(centers))
    return ((1.0 - rate)[:, None] * identity[i - 1] + rate[:, None] * identity[i]).T.contiguous()


class Excitation(nn.Module):
    """Predict smooth gain changes in dB on a 48 kHz real FFT grid.

    Feed centered log envelopes, relative log band energies and flatness in
    that order. Pitch is measured in cents relative to concert A. Gains act
    on magnitude before the host applies phase and manual expression.
    """

    def __init__(self, *, width, bins=513, noise_only=False):
        super().__init__()
        if (
            type(width) is not int
            or width < 1
            or type(bins) is not int
            or bins < 2
            or type(noise_only) is not bool
        ):
            raise ValueError(
                "Expected a positive hidden size, a real FFT grid and a boolean switch"
            )
        self.noise_only = noise_only
        self.width = width
        hz = torch.linspace(0.0, 24000.0, bins)
        self.register_buffer("hz", hz)
        self.register_buffer(
            "periodic",
            _basis(
                [
                    0.0,
                    180.0,
                    330.0,
                    525.0,
                    780.0,
                    1100.0,
                    1530.0,
                    1980.0,
                    2600.0,
                    3350.0,
                    4100.0,
                    5000.0,
                    6400.0,
                    8600.0,
                    12500.0,
                    17600.0,
                    24000.0,
                ],
                hz,
            ),
        )
        self.register_buffer(
            "diffuse",
            _basis(
                [
                    0.0,
                    400.0,
                    800.0,
                    1500.0,
                    2200.0,
                    3200.0,
                    4500.0,
                    6000.0,
                    8200.0,
                    11000.0,
                    14600.0,
                    19100.0,
                    24000.0,
                ],
                hz,
            ),
        )
        self.total = len(self.periodic) + len(self.diffuse) + 1
        self.mapping = nn.Sequential(
            nn.Linear(49, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, self.total),
        )
        nn.init.zeros_(self.mapping[-1].weight)
        nn.init.zeros_(self.mapping[-1].bias)

    def forward(self, spectrum, cents):
        if (
            spectrum.ndim < 2
            or spectrum.shape[-1] != 48
            or cents.shape != spectrum.shape[:-1] + (1,)
        ):
            raise ValueError("Expected 48 spectral features and one pitch per frame")
        if any(
            s.device != self.hz.device or s.dtype != self.hz.dtype or not torch.isfinite(s).all()
            for s in (spectrum, cents)
        ):
            raise ValueError("Expected finite acoustic values on the module's device and dtype")
        x = torch.cat(
            [
                spectrum[..., :32] * 2.0,
                (spectrum[..., 32:44] + 0.55) * 2.0,
                spectrum[..., 44:] * 2.0 - 1.0,
                (cents / 1200.0).clamp(-3.0, 3.0),
            ],
            -1,
        )
        out = self.mapping(x)
        a, b, c = out.split((len(self.periodic), len(self.diffuse), 1), -1)
        noise = (9.0 * torch.tanh(b / 3.0) @ self.diffuse).clamp(-9.0, 9.0)
        if self.noise_only:
            return torch.zeros_like(noise), noise
        f0 = (440.0 * torch.exp2(cents / 1200.0)).clamp(20.0, 21600.0)
        u = self.hz / f0
        tilt = (1.5 - 2.0 * abs(u - 1.0)).clamp(0.0, 1.0) - (1.5 - 2.0 * abs(u - 2.0)).clamp(
            0.0, 1.0
        )
        source = 5.0 * torch.tanh(a / 2.0) @ self.periodic
        return (source + 2.0 * torch.tanh(c) * tilt).clamp(-6.0, 6.0), noise

    def upper(self, spectrum, cents):
        """Return an optional high-band correction with a low noise shelf.

        The periodic source keeps its low bands and uses at most half the
        proposed correction above the crossover. The diffuse source fades
        between pitch-dependent attenuation and its predicted gains. Even
        with a neutral predictor the shelf is active. Gate it with color().
        """

        def ramp(x):
            u = x.clamp(0.0, 1.0)
            return u.square() * (3.0 - 2.0 * u)

        periodic, noise = self(spectrum, cents)
        upper = ramp((self.hz - 640.0) / 480.0)
        f0 = 440.0 * torch.exp2(cents / 1200.0)
        shelf = -6.0 * ramp((f0 - 160.0) / 150.0) * (1.0 - upper)
        return 0.5 * periodic * upper, noise * upper + shelf


def color(h, n, shift, amount=1.0):
    """Keep combined filter power per frame. This does not guarantee equal loudness.

    Amount can be a scalar or one gate per frame. Zero it for inactive frames,
    consonants and explicit breath events. The host provides these masks.
    """
    u, v = shift
    if h.ndim < 2 or h.shape[-1] < 2 or h.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected real source magnitudes in single or double precision")
    if any(
        z.shape != h.shape
        or z.device != h.device
        or z.dtype != h.dtype
        or not torch.isfinite(z).all()
        for z in (h, n, u, v)
    ):
        raise ValueError("Expected finite aligned source filters and gains")
    if (h < 0).any() or (n < 0).any() or (abs(u) > 24.0).any() or (abs(v) > 24.0).any():
        raise ValueError("Expected nonnegative magnitudes and bounded dB changes")
    if isinstance(amount, torch.Tensor):
        if (
            amount.shape != h.shape[:-1] + (1,)
            or amount.device != h.device
            or amount.dtype != h.dtype
            or not ((amount >= 0) & (amount <= 1)).all()
        ):
            raise ValueError("Expected one gate per frame in [0,1]")
    elif type(amount) not in (float, int) or not 0.0 <= amount <= 1.0:
        raise ValueError("Expected a scalar amount in [0,1]")
    a = h * torch.exp(DB * u * amount)
    b = n * torch.exp(DB * v * amount)
    scale = torch.sqrt(
        ((h.square() + n.square()).sum(-1, keepdim=True) + 1.0e-8)
        / ((a.square() + b.square()).sum(-1, keepdim=True) + 1.0e-8)
    )
    out = a * scale, b * scale
    if not all(torch.isfinite(z).all() for z in out):
        raise ValueError("Source magnitudes are out of range")
    return out
