"""Explicit score-only intensity and control separation."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from experiments import fit_accent as fit
from utvocal import analysis_v2 as ac,articulation as art
from utvocal import expression as expr
from utvocal.dsp import SR,HOP,FFT,BINS
from utvocal.svs import accent as model,expressive,wave


def example():
    items = tuple(art.Mora(i*SR//2,(i+1)*SR//2,60+i,"",v)
                  for i,v in zip((0,1,3,4,5),"aiueo"))
    marks = np.array([[x.start,x.start] for x in items])
    p = np.zeros((3*SR//HOP,ac.CHANNELS),np.float32)
    p[:,ac.LEVEL] = -24./model.DB
    p[:,[ac.STRENGTH,ac.ACTIVE]] = 1.
    p[:,ac.PITCH] = -900.
    p[:,ac.BANDS] = p[:,:1]-np.log(len(ac.EDGES)-1)/10.
    return items,marks,p


class Intensity(unittest.TestCase):
    def test_transposition_and_boundary(self):
        notes,marks,p = example()
        shifted = tuple(replace(n,midi=n.midi+7) for n in notes)
        fx = lambda s:model.design(s,marks,register=False)
        np.testing.assert_array_equal(fx(notes),fx(shifted))
        self.assertFalse(np.array_equal(model.design(notes,marks),model.design(shifted,marks)))
        self.assertEqual(fx(notes).shape,(5,model.FEATURES))
        z,w = model.measure(p,notes,marks,0,target=True)
        np.testing.assert_allclose(z,-24.,atol=1.e-5)
        np.testing.assert_array_equal(w,1.)
        p[:,ac.STRENGTH] = .1
        z,w = model.measure(p,notes,marks,0,target=True)
        self.assertFalse(w.any())
        self.assertFalse(model.relative(z,w).any())

    def test_bounded_gain_and_invariants(self):
        notes,marks,p = example()
        before = p.copy()
        y = np.array([16.,4.,-15.,-3.,0.])[:,None]*np.ones((1,5))
        out = model.apply(p,notes,marks,0,y,1.)
        diff = model.measure(out,notes,marks,0)[0][:,2]+24.
        np.testing.assert_allclose(diff,[8.,4.,-8.,-3.,0.],atol=2.e-5)
        np.testing.assert_array_equal(p,before)
        np.testing.assert_array_equal(out[200:300,ac.LEVEL],p[200:300,ac.LEVEL])
        keep = np.ones(ac.CHANNELS,bool)
        keep[[ac.LEVEL,ac.ONSET]] = False
        keep[ac.BANDS] = False
        np.testing.assert_array_equal(out[:,keep],p[:,keep])
        np.testing.assert_allclose(np.exp(10*out[:,ac.BANDS]).sum(1),np.exp(10*out[:,ac.LEVEL]),rtol=2.e-6)
        np.testing.assert_array_equal(p,model.apply(p,notes,marks,0,y,0.))
        p[:,ac.LEVEL] = -2.5
        np.testing.assert_array_equal(p,model.apply(p,notes,marks,0,y,1.))

    def test_train_only_and_song_offsets(self):
        items,marks,p = example()
        y,w = model.measure(p,items,marks,0)
        y += np.arange(len(items))[:,None]*2.
        a = fit.Song("train","a",items,marks,model.relative(y,w),w)
        b = replace(a,split="valid",voice="b")
        with self.assertRaises(ValueError):
            fit.fit([a,b],3.,True)
        with self.assertRaises(ValueError):
            fit.evaluate([a,b],None)
        one = fit.fit([a],3.,True)
        two = fit.fit([replace(a,y=model.relative(y+11.,w))],3.,True)
        np.testing.assert_allclose(one.weights,two.weights,atol=1.e-6)
        self.assertLess(fit.evaluate([b],one)["score"],fit.evaluate([b],None)["score"])

    def test_edit_validation(self):
        state = {"syllable_db":[[0,1,2,3,4]]}
        self.assertEqual(model.edits(state,1).shape,(1,5))
        for bad in ([],[[]],[[True]*5],[[31]*5],[[float("nan")]*5],[[None]*5]):
            with self.assertRaises(ValueError):
                model.edits({"syllable_db":bad},1)
        with self.assertRaises(ValueError):
            model.Linear(np.ones((model.FEATURES,4)),False)


class Gestures(unittest.TestCase):
    def test_press_preserves_first_pair_power(self):
        hz = torch.arange(BINS)*(SR/FFT)
        f0 = hz[8].expand(1,3,1)
        amount = torch.tensor([[[-1.],[0.],[1.]]])
        h = torch.zeros(1,3,BINS)
        h[:,:,8],h[:,:,16],h[:,:,24] = 1.,.3,.2
        out = expressive.press(h,hz,f0,amount)
        torch.testing.assert_close(out.square().sum(-1),h.square().sum(-1))
        torch.testing.assert_close(out[...,24:],h[...,24:])
        balance = 20.*torch.log10(out[...,8]/out[...,16])
        torch.testing.assert_close(balance[:,1:]-balance[:,:-1],torch.full((1,2),-4.5))
        self.assertTrue(torch.equal(out[:,1],h[:,1]))

    def test_neutral_and_unvoiced(self):
        gen = expressive.ExpressiveGenerator(wave.FilterConfig(32,1))
        h,n = torch.rand(1,10,BINS),torch.rand(1,10,BINS)
        voice = torch.ones(1,10,1)
        zero = torch.zeros_like(voice)
        effect = torch.zeros(1,10,len(expr.NAMES))
        fx = expr.Gesture(effect,zero,tuple(True for _ in expr.NAMES),0)
        before = wave.Generator.gesture(gen,h,n,voice*220.,voice,fx)
        after = gen.gesture(h,n,voice*220.,voice,fx)
        for a,b in zip(before,after):
            torch.testing.assert_close(a,b,rtol=0.,atol=0.)
        effect[...,expr.PRESSURE] = effect[...,expr.BREATH] = 1.
        a,b = gen.gesture(h*0,n,voice*220.,zero,fx)
        torch.testing.assert_close(a,torch.zeros_like(h))
        torch.testing.assert_close(b,before[1])
        self.assertTrue(torch.equal(effect[...,expr.BREATH],voice[...,0]))
        self.assertFalse(effect[...,expr.TENSION].any())
