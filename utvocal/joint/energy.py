"""Optional consistency of periodic excitation and a calibrated score envelope.

The acoustic model predicts broadband power independently of the fine envelope.
During score rendering a personalized envelope can contradict those powers.
Only the oscillator's private copy of the low-band energy distribution changes.
"""

import torch

from .. import analysis_v2 as ac, v2


MODES = ("legacy", "floor", "limit", "smooth", "dense")


def measures(weights, hz):
    """Fraction used by the pinned oscillator's upper energy correction."""
    cross = ((hz-3800.)/400.).clamp(0., 1.)
    w2 = weights.square()
    return (w2*cross).sum(-1, keepdim=True)/w2.sum(-1, keepdim=True).clamp_min(1.e-9)


def power(controls):
    bands = torch.exp(10.*controls[..., ac.BANDS][..., :6])
    low = bands[..., :4].sum(-1, keepdim=True)
    high = bands[..., 4:5]+.5*bands[..., 5:6]
    return low, high


def redistribute(p, low, high, ratio, apply):
    """Preserve total carrier energy and both within-group power ratios."""
    total = low+high
    r = ratio.clamp(1.e-8, 1.-1.e-6)
    gains = torch.cat((total*(1.-r)/low.clamp_min(1.e-24), total*r/high.clamp_min(1.e-24)), -1)
    shift = gains.clamp_min(1.e-24).log()*.1
    x = p.clone()
    a = ac.BANDS.start
    before = p[..., a:a+6]
    changed = torch.cat((before[..., :4]+shift[..., :1], before[..., 4:]+shift[..., 1:]), -1)
    x[..., a:a+6] = torch.where(apply, changed, before)
    return x


class EnergyCarrier(v2.Carrier):
    def __init__(self, mode):
        if mode not in MODES[1:]:
            raise ValueError("Unknown oscillator consistency mode")
        super().__init__(anchored=True)
        self.mode = mode
        self.register_buffer("dense", torch.arange(25., 6500., 50.), persistent=False)

    def aligned(self, p, target):
        low, high = power(p)
        expected = high/(low+high).clamp_min(1.e-9)
        if self.mode == "dense":
            freq = self.dense.expand(*target.shape[:-1], -1)
            shape = v2.interpolate(p[..., ac.ENV]*5, self.knots, freq)
        else:
            hz = 440*torch.exp2(target/1200)
            freq = hz*self.orders
            shape = self.profile(p, hz)
        weights = shape.clamp(-12., 1.).exp()*v2.lowpass(freq)
        observed = measures(weights, freq)
        if self.mode in ("floor", "limit"):
            # Roughly -3 dB at most. 'limit' also bounds positive boosts.
            desired = expected.maximum(.5*observed)
            if self.mode == "limit":
                desired = desired.minimum(2.*observed)
        elif self.mode == "smooth":
            desired = (.5*observed+.5*expected)
        else:
            # A smooth reference averages across denser sampling locations.
            desired = observed
        use = (v2.strength(p) > 0.) & (low+high > 1.e-9) & (desired != expected)
        return redistribute(p, low, high, desired, use)

    def forward(self, p, target, quadrature=None, *, gesture=None):
        return super().forward(self.aligned(p, target), target, quadrature, gesture=gesture)


def configure(codec, mode):
    """Use with score generation only, before rendering any phrases."""
    from ..runtime_v2 import V2Codec
    if not isinstance(codec, V2Codec) or codec.mode != "auto" or mode not in MODES:
        raise ValueError("Expected a pitched score codec and known mode")
    old = codec.model.carrier
    if type(old) not in (v2.Carrier, EnergyCarrier) or not old.anchored:
        raise ValueError("Use the standard anchored oscillator without a grid override")
    new = v2.Carrier(anchored=True) if mode == "legacy" else EnergyCarrier(mode)
    new.load_state_dict(old.state_dict())
    codec.model.carrier = new.to(codec.device).eval()
