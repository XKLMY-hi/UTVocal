from dataclasses import replace
import unittest

import numpy as np
import torch

from utvocal import analysis_v2 as ac, bandwidth
from utvocal.dsp import SR
from utvocal.pretrain.objective import Objective
from utvocal.pretrain.runner import Recipe
from utvocal.v2 import EditableCodec, ModelConfig


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = ModelConfig(width=32,depth=1,encoder_depth=1,tokens_per_block=4,
                               latent=64,synthesis="anchored")
        t = np.arange(8*960)/SR
        rng = np.random.default_rng(42)
        x = np.stack([.17*np.sin(2*np.pi*240*t)+.005*rng.normal(size=t.shape),
                      rng.normal(size=t.shape)*.035]).astype("float32")
        self.x = torch.tensor(x)
        self.p = torch.tensor(np.stack([ac.analyze(w) for w in x]))

    def test_paired_initialization_and_masked_encoder(self):
        torch.manual_seed(531)
        old = EditableCodec(self.cfg)
        torch.manual_seed(531)
        masked = EditableCodec(replace(self.cfg,condition_encoder=False))
        for k,v in old.state_dict().items():
            self.assertTrue(torch.equal(v,masked.state_dict()[k]))
        alt = self.p.clone()
        alt[...,ac.ENV] = self.p[...,ac.ENV].flip(-1)
        alt[...,ac.PITCH] += 240
        # Only the envelope and explicit F0 change, keeping band power and mask fixed.
        with torch.no_grad():
            z = masked.encode(self.x,self.p)
            self.assertTrue(torch.equal(z,masked.encode(self.x,alt)))
            self.assertFalse(torch.equal(old.encode(self.x,self.p),old.encode(self.x,alt)))
            ref = masked.predict(z,self.p)[0]
            self.assertFalse(torch.equal(ref,masked.predict(z,alt)[0]))
        with self.assertRaises(ValueError):
            replace(self.cfg,condition_encoder=1)
        with self.assertRaises(ValueError):
            Recipe(self.cfg,"smoke",4,2,8,1,2,2,1,split_high=1)

    def test_clip_dropout_preserves_paired_randomness(self):
        z = torch.ones((32,28,8))
        def draw(rate):
            g = torch.Generator().manual_seed(715)
            return Objective.corrupt(z,g,rate),torch.randn((7,),generator=g)
        base,noise = draw(0)
        y,other = draw(.25)
        missing = (y==0).all(dim=(1,2))
        self.assertTrue(missing.any() and not missing.all())
        self.assertTrue(torch.equal(y[~missing],base[~missing]))
        self.assertTrue(torch.equal(noise,other))
        for value in (1.,-.01,False,float("nan"),None):
            with self.assertRaises(ValueError):
                Recipe(self.cfg,"smoke",4,2,8,1,2,2,1,clip_dropout=value)

    def test_bfloat16_forward_and_backward(self):
        # CPU checks autocast boundaries and gradients, not GPU speed or kernel support.
        for conditioned in (True,False):
            model = EditableCodec(replace(self.cfg,condition_encoder=conditioned))
            item = Objective()(model,self.x,self.p,torch.Generator().manual_seed(871),
                               regularize=True,bf16=True)
            self.assertEqual(item["loss"].dtype,torch.float32)
            self.assertTrue(all(torch.isfinite(x) for x in item.values()))
            item["loss"].backward()
            self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all()
                                for x in model.parameters()))
            self.assertGreater(float(model.spectrum_head.weight.grad.abs().sum()),0)
            if not conditioned:
                self.assertFalse(model.analysis[0].weight.grad[:,-ac.PITCH:].any())

    def test_upper_validation_matches_decode(self):
        model = EditableCodec(self.cfg).eval()
        loss = Objective()
        with torch.inference_mode():
            result = loss.validation(model,self.x,self.p,seed=491,split_high=True)
            s = model.spectrum(self.x)
            z = model.encode_spectrum(s,self.p)
            q = model.carrier.quadrature(model.carrier.analyze_phase(self.x,self.p))
            noise = torch.randn(self.x.shape,generator=torch.Generator().manual_seed(491))
            for label,code in (("full",z),("muted",torch.zeros_like(z))):
                r = bandwidth.restore(model,model.residual(code,self.p,noise),self.p,bandwidth.analyze(s))
                y = model.render(r,self.p,self.p[...,ac.PITCH:ac.PITCH+1],q)
                sc,mag = loss.spectral(y,self.x)
                expected = sc+mag+.5*loss.energy(model,y,self.x)
                torch.testing.assert_close(result[label],expected)


if __name__=="__main__":
    unittest.main()
