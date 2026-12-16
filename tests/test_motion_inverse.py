import unittest

import numpy as np
import torch

from experiments import recover_motion as rm
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR,HOP
from utvocal.joint import deblur as d


def controls():
    t = torch.Generator().manual_seed(4)
    x = torch.rand(3,61,ac.CHANNELS,generator=t)
    x[:,:,ac.STRENGTH] = x[:,:,ac.ACTIVE] = 1.
    x[:,:,ac.ENV] -= x[:,:,ac.ENV].amax(-1,keepdim=True)
    x[:,:,ac.PITCH] = -900.
    return x


class TemporalInverse(unittest.TestCase):
    def test_hann_interpolation_is_normalized_and_symmetric(self):
        self.assertAlmostEqual(float(d.KERNEL.sum()),1.)
        np.testing.assert_array_equal(d.KERNEL,d.KERNEL[::-1])
        self.assertTrue((d.KERNEL>=0.).all())
        self.assertEqual(len(d.KERNEL),2*d.RADIUS+1)
        self.assertGreater(d.KERNEL[d.RADIUS],d.KERNEL[d.RADIUS-1])

    def test_static_and_unvoiced_are_unaffected(self):
        x = controls()
        q = x[:,:1].expand_as(x)
        torch.testing.assert_close(d.correct(q),q,rtol=0.,atol=1.e-6)
        x[0,:,ac.ACTIVE] = 0
        x[1,30,ac.STRENGTH] = .4
        y = d.correct(x)
        self.assertTrue(torch.equal(y[0],x[0]))
        self.assertTrue(torch.equal(y[1,25:36],x[1,25:36]))
        self.assertFalse(torch.equal(y[2],x[2]))

    def test_no_pitch_dependence_and_correction_is_bounded(self):
        p = controls()
        q = d.correct(p,2.,3.)
        changed = p.clone()
        changed[...,ac.PITCH]+=1200.
        self.assertTrue(torch.equal(d.correct(changed,2.,3.)[...,ac.ENV],q[...,ac.ENV]))
        self.assertTrue(torch.equal(p[...,:ac.ENV.start],q[...,:ac.ENV.start]))
        self.assertTrue(torch.equal(p[...,ac.ENV.stop:],q[...,ac.ENV.stop:]))
        self.assertLessEqual(float((q-p).abs().max())*d.DB,3.00001)
        self.assertEqual(float(q[...,ac.ENV].amax()),0.)
        self.assertIs(d.correct(p,0.),p)
        for args in ((5.,3.),(1.,0.),(np.nan,4.)):
            with self.assertRaises(ValueError):
                d.correct(p,*args)

    def test_only_target_analyzer_frames_used(self):
        n = 3
        x = np.arange(rm.LENGTH*HOP)/SR
        audio = np.array([.2*np.sin(2*np.pi*(220+j*12)*x) for j in range(n)],np.float32)
        pitch = np.repeat(1200*np.log2((220+np.arange(n)*12)/440.)[:,None],rm.LENGTH,axis=1)
        windows = ((0,15,33),(3,20,28),(4,14,34))
        c = rm.Clips(np.zeros((n,rm.LENGTH,ac.CHANNELS)),windows,None,None,None,None)
        frames,local,error = rm.central(audio,c,pitch)
        self.assertEqual(len(error),n)
        self.assertLess(float(error.max()),1.)
        for i,((_,a,b),(_,u,v)) in enumerate(zip(windows,local,strict=True)):
            direct = ac.analyze(audio[i],version=ac.REFINED)
            np.testing.assert_allclose(frames[u:v,ac.ENV],direct[a:b,ac.ENV],atol=1.e-5)

    def test_model_choice_equalizes_songs_then_singers(self):
        row = lambda value: dict(likeness=value,vector_error=0.,step_error=0.)
        a = {k+"/0":dict(songs={str(i):row(1. if k=="one" else 0.) for i in range(9)}) for k in rm.MODELS}
        b = {k+"/0":dict(songs={"1":row(0. if k=="one" else 2.)}) for k in rm.MODELS}
        scores,k = rm.criteria({"a":a,"b":b})
        self.assertEqual(k,"one")
        self.assertEqual(scores[k],.5)
