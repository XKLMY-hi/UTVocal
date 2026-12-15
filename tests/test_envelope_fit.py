import unittest

import numpy as np
import torch

from experiments.fit_envelope import variants, solve_tridiagonal, weights, hermite, invert, local_weights
from experiments.target_envelope import FilteredCarrier
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR


class EnvelopeFitTests(unittest.TestCase):
    def test_batched_solver(self):
        rng = np.random.default_rng(324)
        diag = rng.uniform(2,3,(7,32))
        off = rng.uniform(-.4,.4,(7,31))
        b = rng.normal(size=diag.shape)
        fit = solve_tridiagonal(diag,off,b)
        for d,f,r,x in zip(diag,off,b,fit):
            matrix = np.diag(d)+np.diag(f,1)+np.diag(f,-1)
            np.testing.assert_allclose(matrix@x,r,atol=1e-10)

    def test_dc_and_boundaries(self):
        for f in (69,240,528,812,1201):
            w = weights(f,250,.12)
            np.testing.assert_allclose(w.sum(axis=1),1.,atol=1e-8)
            for noise in (.075,.15):
                g,b = local_weights(f,noise)
                np.testing.assert_allclose(g.sum(axis=1),1.,atol=1e-8)
                np.testing.assert_allclose(b[:int(f//125)],b[0],atol=1e-8)
        y = np.array([[1.,-2.,5.,1.]])
        pos = np.array([[-4.,0.,1.,2.,3.,5.]])
        np.testing.assert_array_equal(hermite(y,pos,1.),[[1,1,-2,5,1,1]])
        with self.assertRaises(ValueError):
            invert(None,None,None,0)

    def test_no_change_to_f0_or_unvoiced_features(self):
        t = np.arange(SR//4*4)/SR
        x = ((.15*np.cos(2*np.pi*170*t)+.04*np.sin(2*np.pi*340*t))*(t<.6)).astype("float32")
        p = ac.analyze(x)
        q = dict(variants(x,p,reduced=True))
        self.assertIn("blend",q)
        for v in q.values():
            np.testing.assert_array_equal(v[:,:ac.ENV.start],p[:,:ac.ENV.start])
            np.testing.assert_array_equal(v[:,ac.ENV.stop:],p[:,ac.ENV.stop:])
            np.testing.assert_allclose(v[p[:,ac.STRENGTH]==0],p[p[:,ac.STRENGTH]==0],atol=1e-6)
            self.assertTrue(np.isfinite(v).all())
            self.assertLessEqual(v[:,ac.ENV].max(),0.)
            self.assertGreaterEqual(v[:,ac.ENV].min(),-ac.LOG_SPAN/5-1e-6)

    def test_target_filter_only_depends_on_command_and_envelope(self):
        p = torch.zeros(1,2,ac.CHANNELS)
        hz = torch.tensor([[[180.],[750.]]])
        c = FilteredCarrier(True)
        for mode in ("point","log","power","linear_mix","amplitude"):
            c.rule = mode
            p[...,ac.ENV] = -.3
            flat = c.profile(p,hz)
            torch.testing.assert_close(flat,torch.full_like(flat,-1.5))
            p[...,ac.ENV] = torch.linspace(-.4,0,len(ac.KNOTS))
            a = c.profile(p,hz)
            p[...,ac.PITCH] += 500.
            torch.testing.assert_close(a,c.profile(p,hz))
            if mode=="point":
                ref = a
            else:
                torch.testing.assert_close(a[:,0],ref[:,0])
                self.assertFalse(torch.equal(a[:,1],ref[:,1]))


if __name__=="__main__":
    unittest.main()
