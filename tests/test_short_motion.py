from types import SimpleNamespace
import unittest

import numpy as np

from experiments import short_motion as sm, paired_motion as pm
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP,SR
from utvocal.joint.recordings import Phone


class ShortMotion(unittest.TestCase):
    def test_offset_and_common_gain_do_not_create_movement(self):
        x = np.zeros((16,ac.CHANNELS))
        x[:,ac.ENV] = np.arange(16)[:,None]*.01 + np.linspace(-.25,0.,32)
        r = sm.measures(x,x)
        self.assertAlmostEqual(r["d10"],0.)
        self.assertAlmostEqual(r["trend"],0.)
        self.assertAlmostEqual(r["step_error"],0.)
        with self.assertRaises(ValueError):
            sm.measures(x[:6],x[:6])

    def test_reversing_a_drift_preserves_size_but_changes_direction(self):
        x = np.zeros((18,ac.CHANNELS))
        x[:,ac.ENV] = np.outer(np.arange(18)*.02,np.linspace(-1.,0.,32))
        r = sm.measures(x,x[::-1])
        self.assertAlmostEqual(r["direction"],-1.)
        self.assertAlmostEqual(r["trend"],r["d10"])
        self.assertAlmostEqual(r["other"],0.)
        self.assertAlmostEqual(r["vector_error"],2*r["d10"])
        self.assertAlmostEqual(r["step_error"],0.)
        self.assertAlmostEqual(r["db"],0.)

    def test_grid_plus_spectrum_is_exact(self):
        a,b,c,d = np.random.default_rng(123).normal(size=(4,20,32))
        grid,movement = sm.crossed(a,b,c,d)
        np.testing.assert_allclose(grid+movement,d-a)
        np.testing.assert_array_equal(sm.crossed(a,a,b,b)[0],0.)
        np.testing.assert_array_equal(sm.crossed(a,b,a,b)[1],0.)

    def test_harmonic_grid_reproduces_the_actual_analysis(self):
        t = np.arange(HOP*80)/SR
        phase = 2*np.pi*(260*t+120*t*t)
        x = (.2*np.cos(phase)+.13*np.sin(3*phase)+.035*np.sin(6*phase)).astype(np.float32)
        measured = ac.analyze(x,version=ac.REFINED)
        r = sm.split_grid(x,measured,[(0,10,32),(1,40,60)])
        self.assertEqual(set(r),{0,1})
        self.assertEqual(r[0]["steps"],20)
        self.assertGreater(r[0]["grid"],0.)
        self.assertAlmostEqual(r[1]["d10"],sm.measures(measured[40:60],measured[40:60])["d10"],places=4)
        with self.assertRaises(ValueError):
            sm.split_grid(x[1:],measured,[(0,15,37)])

    def test_steady_intervention_preserves_pitch_and_consonants(self):
        p = np.random.default_rng(43).uniform(size=(18,ac.CHANNELS)).astype(np.float32)
        p[:,ac.ACTIVE]=1.
        x = pm.perf.Prediction(None,SimpleNamespace(pitch=p[:,ac.PITCH]),p,None,None)
        y = pm.constant(x,[Phone("k",0,5*HOP),Phone("a",5*HOP,18*HOP)])
        np.testing.assert_array_equal(y.controls[:5],x.controls[:5])
        np.testing.assert_array_equal(y.controls[:,ac.PITCH],p[:,ac.PITCH])
        np.testing.assert_array_equal(np.ptp(y.controls[5:,ac.ENV],axis=0),0.)
        self.assertGreater(np.ptp(x.controls[5:,ac.ENV],axis=0).sum(),.1)

    def test_short_windows_exclude_long_lag_only(self):
        x = np.zeros((18,ac.CHANNELS))
        stats = sm.summarize([sm.measures(x[:9],x[:9]),sm.measures(x,x)])
        self.assertEqual(stats["n"]["d50"],1)
        self.assertEqual(stats["n"]["d10"],2)
