"""Motion comes from the score preview. An absolute F0 edit never drives it."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from experiments import fit_nuance as fit
from utvocal import acoustic as am,analysis_v2 as ac,articulation as art
from utvocal.dsp import HOP,SR
from utvocal.svs import nuance as nu,precision


class Nuance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.items = (art.Mora(20*HOP,120*HOP,60,"k","a"),art.Mora(130*HOP,SR,65,"m","u"))
        cls.marks = np.array([[10,20],[121,130]])*HOP
        cls.plan = am.design(cls.items,cls.marks,SR+20*HOP)
        z = np.zeros((len(cls.plan.on),am.OUT))
        z[:,0] = -.5
        z[:,1] = 1.
        cls.x = am.controls(z,cls.plan)
        cls.guide = np.sin(np.arange(len(z))*.15).astype(np.float32)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def test_reject_bad_preview(self):
        delta = nu.driver(self.plan.pitch+70*self.guide,self.plan.pitch)
        np.testing.assert_allclose(delta,self.guide,atol=2.e-6)
        for bad in (None,delta[:-1].tolist(),[np.nan]*len(delta),[True]*len(delta)):
            with self.assertRaises(ValueError):
                nu.read({nu.CONTROL:bad},len(delta))
        np.testing.assert_array_equal(nu.read({nu.CONTROL:delta.tolist()},len(delta)),delta)

    def test_motion_does_not_move_the_score_or_modify_closures(self):
        net = nu.Motion(nu.Structure(32,1)).eval()
        def generate(x,seed=211,gain="joint"):
            return nu.apply(net,dict(steps=2,gain=gain,amount=1.),x,self.items,self.marks,0,self.guide,seed)
        a = generate(self.x)
        shifted = self.x.copy()
        shifted[:,ac.PITCH] += 240.
        b = generate(shifted)
        same = np.arange(ac.CHANNELS)!=ac.PITCH
        np.testing.assert_array_equal(a[:,same],b[:,same])
        np.testing.assert_array_equal(a,generate(self.x))
        np.testing.assert_array_equal(a[:,ac.PITCH],self.x[:,ac.PITCH])
        np.testing.assert_array_equal(a[:,ac.STRENGTH],self.x[:,ac.STRENGTH])
        np.testing.assert_array_equal(a[:20],self.x[:20])
        self.assertFalse(np.array_equal(a,generate(self.x,212)))
        self.assertLess(abs(float((a[20:120,ac.LEVEL]-self.x[20:120,ac.LEVEL]).mean())),1.e-6)
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(np.exp(a[:,ac.BANDS]*10.).sum(1),np.exp(a[:,ac.LEVEL]*10.),
                                   rtol=4.e-6,atol=1.e-10)
        np.testing.assert_array_equal(generate(self.x,gain="energy")[:,ac.ENV],self.x[:,ac.ENV])
        np.testing.assert_array_equal(generate(self.x,gain="shape")[:,ac.LEVEL],self.x[:,ac.LEVEL])
        with self.assertRaises(ValueError):
            generate(self.x,-1)

    def test_residual_invariance_and_partitions(self):
        segment = self.x[30:30+nu.HOLD].copy()
        color,g,y = fit.observe(segment,"a",60)
        segment[:,ac.PITCH] += 300.
        segment[:,ac.BANDS] += .09
        segment[:,ac.LEVEL] += .09
        other = fit.observe(segment,"a",60)
        for a,b in zip((color,g,y),other,strict=True):
            np.testing.assert_allclose(a,b,atol=5.e-6)
        r = fit.Sample("valid","fixture","example",0,1,color,g,y)
        with self.assertRaises(ValueError):
            fit.Study([r,replace(r,role="train")],"cpu")
        with self.assertRaises(ValueError):
            fit.Study([r],"cpu").draw(np.random.default_rng(1),2)
        with self.assertRaises(ValueError):
            list(fit.collect(None,"valid",songs_only=True))
        for style in ("vocal_fry","trill","lip_trill","spoken"):
            row = dict(domain="vocalset",style="arpeggios/"+style,vowel="i",frames=500)
            self.assertEqual(list(fit.spans(row)),[])
        self.assertEqual(list(fit.spans(dict(domain="texture"))),[])

    def test_independent_ablation_cannot_use_the_pulse(self):
        device = torch.device("cpu")
        g = torch.from_numpy(self.guide[None,:nu.HOLD])
        for white in (True,False):
            model = nu.Motion(nu.Structure(32,1,False,not white))
            color = torch.zeros(1,1,nu.COLOR)
            def draw(z):
                return model.sample(color,z,precision.generator(device,1437,0,0),3)
            torch.testing.assert_close(draw(g),draw(-g),atol=0.,rtol=0.)
            with self.assertRaises(ValueError):
                model.sample(color,g,None,0)
            spec = dict(structure=vars(model.spec),amount=.8,steps=4,gain="joint",partition="A",data="B")
            nu.checked(spec,model.state_dict(),spec)
            with self.assertRaises(ValueError):
                nu.checked(spec,model.state_dict(),dict(spec,partition="C"))
            with self.assertRaises(ValueError):
                nu.checked(dict(spec,amount=np.nan),model.state_dict(),spec)
