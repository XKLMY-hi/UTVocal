import unittest
from unittest.mock import Mock

import torch

from utvocal import analysis_v2 as ac, v2
from utvocal.joint import energy
from utvocal.runtime_v2 import V2Codec


class EnergyTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(148)
        self.p = torch.rand((2,32,ac.CHANNELS), generator=rng)*-.18
        self.p[..., ac.ACTIVE] = 1.
        self.p[..., ac.STRENGTH] = .98
        self.p[:,0,ac.ACTIVE] = 0.
        self.p[..., ac.BANDS] -= .7
        self.p[..., ac.BANDS.start+4:ac.BANDS.start+6] -= .8
        self.target = torch.linspace(-850, 1340, 32)[None,:,None].expand(2,-1,-1)

    def test_preserve_carrier_energy_and_other_controls(self):
        initial = self.p.clone()
        lo, hi = energy.power(initial)
        for method in energy.MODES[1:]:
            y = energy.EnergyCarrier(method).aligned(self.p, self.target)
            a, b = energy.power(y)
            torch.testing.assert_close(a+b, lo+hi, rtol=2.e-6, atol=1.e-9)
            self.assertTrue(torch.equal(initial, self.p))
            self.assertTrue(torch.equal(y[:,0], initial[:,0]))
            self.assertTrue(torch.equal(y[..., :ac.BANDS.start], initial[..., :ac.BANDS.start]))
            self.assertTrue(torch.equal(y[..., ac.BANDS.start+6:], initial[..., ac.BANDS.start+6:]))
            self.assertTrue(((hi-b).abs() > 1.e-7).any())
            self.assertTrue(torch.isfinite(energy.EnergyCarrier(method)(self.p, self.target)).all())

    def test_bounded_ratio_and_band_scaling(self):
        model = energy.EnergyCarrier("limit")
        hz = 440*torch.exp2(self.target/1200)
        x = model.profile(self.p,hz).exp()*v2.lowpass(hz*model.orders)
        obs = energy.measures(x,hz*model.orders)
        y = model.aligned(self.p, self.target)
        a, b = energy.power(y)
        actual = b/(a+b)
        self.assertTrue((actual[:,1:] >= .5*obs[:,1:]-1.e-6).all())
        self.assertTrue((actual[:,1:] <= 2.*obs[:,1:]+1.e-6).all())
        change = (y-self.p)[..., ac.BANDS]
        torch.testing.assert_close(change[..., :4], change[..., :1].expand(-1,-1,4))
        torch.testing.assert_close(change[..., 4], change[..., 5])

    def test_disable_restores_carrier_and_no_inplace_side_effect(self):
        instance = Mock(spec=V2Codec)
        instance.mode, instance.device = "auto", "cpu"
        instance.model = Mock()
        instance.model.carrier = v2.Carrier(True)
        raw = instance.model.carrier(self.p, self.target)
        energy.configure(instance, "floor")
        self.assertFalse(torch.equal(raw, instance.model.carrier(self.p, self.target)))
        energy.configure(instance, "legacy")
        self.assertTrue(torch.equal(raw, instance.model.carrier(self.p, self.target)))
        instance.mode = "material"
        with self.assertRaises(ValueError):
            energy.configure(instance, "limit")
        instance.mode = "auto"
        instance.model.carrier = v2.Carrier(False)
        with self.assertRaises(ValueError):
            energy.configure(instance, "limit")
        with self.assertRaises(ValueError):
            energy.EnergyCarrier("other")
