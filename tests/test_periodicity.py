from unittest import TestCase
import unittest

import numpy as np

from utvocal import analysis_v2 as ac,periodicity
from utvocal.dsp import HOP,SR


class PeriodicityTests(TestCase):
    def test_legacy_and_no_octave_jump(self):
        rng = np.random.default_rng(729)
        t = np.arange(2048)/SR
        hz = np.geomspace(74.,1040.,200)[:,None]
        phase = 2*np.pi*hz*t
        sine = np.sin(phase)+.27*np.cos(3*phase)
        cases = np.concatenate((sine,rng.normal(size=sine.shape),np.zeros((1,len(t)))))
        for dtype in ("f","d"):
            frames = cases.astype(dtype)
            a,b = ac.periodic(frames)
            c,d = periodicity.periodic(frames,radius=0.)
            np.testing.assert_array_equal(a,c)
            np.testing.assert_array_equal(b,d)
            fixed,reliability = periodicity.periodic(frames)
            np.testing.assert_allclose(fixed[:len(hz)],hz[:,0],rtol=.002)
            self.assertLess(float(abs(1200*np.log2(fixed/a)).max()),225.)
            self.assertFalse(reliability[-1])
            self.assertTrue(np.isfinite(fixed).all() and np.isfinite(reliability).all())
            self.assertTrue((reliability>=b-1e-8).all())

    def test_high_harmonics(self):
        t = np.arange(SR//2)/SR
        f = 225.
        x = .15*np.sin(2*np.pi*f*t)
        for j in range(23,31):
            x += .008*np.sin(2*np.pi*j*f*t+j*j)
        frames = np.lib.stride_tricks.sliding_window_view(x.astype("f"),2048)[::HOP]
        conventional = periodicity.periodic(frames,radius=0.)[0]
        fixed,conf = periodicity.periodic(frames)
        self.assertGreater(float(np.median(abs(conventional-f))),7.)
        self.assertLess(float(np.max(abs(fixed-f))),.1)
        self.assertGreater(float(conf.min()),.99)
        old = ac.analyze(x)
        refined = ac.analyze(x,version=ac.REFINED)
        np.testing.assert_array_equal(old[:,ac.BANDS],refined[:,ac.BANDS])
        np.testing.assert_allclose(ac.analyze(x,chunk=3,version=ac.REFINED),refined,atol=1e-5)
        np.testing.assert_array_equal(ac.analyze(x,"material",version=ac.REFINED),ac.analyze(x,"material"))
        self.assertGreater(float(np.median(old[:,ac.PITCH]-refined[:,ac.PITCH])),50.)
        with self.assertRaisesRegex(ValueError,"version"):
            ac.analyze(x,version="invalid")
        for bad in (-1.,.5,float("nan")):
            with self.assertRaises(ValueError):
                periodicity.periodic(frames,radius=bad)


if __name__=="__main__":
    unittest.main()
