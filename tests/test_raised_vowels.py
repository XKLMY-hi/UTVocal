import math
import unittest

import numpy as np
import torch

from experiments.natural_high import amplitudes,select,WINDOW
from experiments.raised_vowels import summarize
from experiments.sparse_carrier import SparseCarrier
from utvocal import high_grid as hp
from experiments.bank_grid import sampled
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR,HOP


class HighVowels(unittest.TestCase):
    def test_low_targets_and_source_pitch_interventions(self):
        torch.set_num_threads(2)
        carrier = SparseCarrier(True)
        rng = torch.Generator().manual_seed(907)
        p = torch.rand((2,24,ac.CHANNELS),generator=rng)
        p[...,ac.ENV] *= -1.5
        hz = torch.linspace(100.,1200.,24)[None,:,None].expand(2,-1,-1)
        initial = carrier.profile(p,hz)
        for rule in ("peak","cap","support","power","half","full","higher","all",
                     "project","tight","light","joint","gentle"):
            carrier.rule = rule
            changed = carrier.profile(p,hz)
            keep = hz.squeeze(-1)<=410.
            self.assertTrue(torch.equal(changed[keep],initial[keep]))
            self.assertTrue(torch.isfinite(changed).all())
            self.assertFalse(torch.equal(changed[~keep],initial[~keep]))
            newer = p.clone()
            newer[...,ac.PITCH] += 1200.
            self.assertTrue(torch.equal(changed,carrier.profile(newer,hz)))
        carrier.rule = "unrecognized"
        with self.assertRaises(ValueError):
            carrier.profile(p,hz)

    def test_projected_grid_respects_offset_and_normal_equations(self):
        x = np.array(ac.KNOTS)
        rng = np.random.default_rng(5143)
        y = rng.normal(size=len(x))
        for f0 in (400., 518.5, 645., 910., 1200.):
            grid = f0*np.arange(1, hp.COUNT+1)
            point = hp.interpolation(x, grid) @ y
            restore = hp.interpolation(grid, x)
            d = hp.correction(f0, 1.)
            np.testing.assert_allclose(d@np.ones(len(x)), 0., atol=1.e-12)
            weights = np.clip((5400.-x)/1200., 0., 1.)
            e = restore@point-y
            shift = d@y
            after = e+restore@shift
            np.testing.assert_allclose(restore.T@(weights*after)+shift, 0., atol=1.e-12)
            self.assertLess(np.sum(weights*after**2)+shift@shift, np.sum(weights*e**2))
            ideal = restore@point
            np.testing.assert_allclose(sampled(y, f0), ideal-ideal.mean(), atol=1.e-10)
        with self.assertRaises(ValueError):
            hp.correction(80., 1.)
        with self.assertRaises(ValueError):
            hp.correction(640., 0.)

    def test_lookup_boundaries_and_upper_limit(self):
        carrier = SparseCarrier(True)
        hz = torch.tensor([400., 410., 710., 710.001, 1200., 1300.])[None,:,None]
        p = torch.zeros((1,hz.shape[1],ac.CHANNELS))
        p[...,ac.ENV] = torch.arange(32).float().sin()-.99
        initial = carrier.profile(p,hz)
        carrier.rule = "project"
        q = carrier.profile(p,hz)
        self.assertTrue(torch.equal(initial[:,:2], q[:,:2]))
        self.assertTrue(torch.equal(initial[:,4:], q[:,4:]))
        self.assertLess(float(torch.max(abs(q[:,2]-q[:,3]))), .002)
        self.assertLessEqual(float(torch.max(abs(initial-q))), 9*math.log(10)/20+1.e-5)

    def test_long_note_projection_matches_short_chunks(self):
        torch.set_num_threads(1)
        carrier = hp.GridCarrier(True, rule="joint")
        hz = torch.linspace(300., 1150., 2101)[None, :, None]
        p = torch.zeros((1,hz.shape[1],ac.CHANNELS))
        p[...,ac.ENV] = torch.linspace(0.,-1.,len(ac.KNOTS))
        a = carrier.profile(p, hz)
        b = torch.cat([carrier.profile(x, h) for x, h in zip(p.split(750,1), hz.split(750,1))], 1)
        torch.testing.assert_close(a, b)
        self.assertNotIn("projection_table", carrier.state_dict())

    def test_grid_integration_and_limits(self):
        carrier = SparseCarrier()
        carrier.rule = "full"
        p = torch.zeros((1,1,ac.CHANNELS))
        hz = torch.ones_like(p[...,:1])*750.
        self.assertTrue(torch.equal(carrier.profile(p,hz),torch.zeros(1,1,80)))
        p[...,ac.ENV] = -torch.arange(1,33)*.05
        profile = carrier.profile(p,hz)[0,0]
        expected0 = -.25-3*math.log(10)/20
        self.assertAlmostEqual(float(profile[0]),expected0,places=5)
        for k in (2,3,4,7):
            f = (np.arange(4)/4-.375+k)*750.
            h = np.interp(f,ac.KNOTS,-np.arange(1,33)*.25)
            self.assertAlmostEqual(float(profile[k-1]),np.log(np.exp(2*h).mean())/2,places=5)
        p[...,ac.ENV.start+5] = -1.
        self.assertAlmostEqual(float(carrier.profile(p,hz)[0,0,0]),-5.+9*math.log(10)/20,places=5)

    def test_harmonic_bands_and_pitch_bin(self):
        n = WINDOW*HOP
        t = np.arange(n)/SR
        x = sum(a*np.sin(2*np.pi*523.25*i*t) for i,a in enumerate((1.,.5,.25,.125),1))
        levels = amplitudes(x,523.25,4)
        np.testing.assert_allclose(np.diff(levels),20*np.log10(.5),atol=.02)
        np.testing.assert_allclose(amplitudes(.1*x,523.25,4),levels,atol=1e-5)
        with self.assertRaises(ValueError):
            amplitudes(x[:-1],523.25,4)
        p = np.zeros((WINDOW*4,ac.CHANNELS))
        p[:,ac.STRENGTH] = 1.
        p[:,ac.PITCH] = 300.
        self.assertEqual(list(select(p))[0][:2],(72,0))
        p[::4,ac.PITCH] += 90.
        self.assertFalse(list(select(p)))

    def test_report_with_matched_hits_and_losses(self):
        def entry(hit):
            val = dict(hit=hit,margin=float(hit))
            return dict(own=val,fixed=val,drift_db=0.,peak=.2,
                        pitch=dict(within_50=3,frames=4,octave_errors=0))
        table = summarize([dict(label=i,scores={"point/12":entry(i==1),"full/12":entry(i!=1)})
                           for i in range(3)])
        scores = table["scores"]["full/12"]
        self.assertEqual(scores["fixed_wins"],2)
        self.assertEqual(scores["fixed_losses"],1)
        self.assertEqual(scores["frames"],12)
