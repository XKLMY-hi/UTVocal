"""Rendered, conditional validation must propagate through only the response."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments import fit_response as study,render_motion
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP,SR
from utvocal.svs import balance,checks,fixture,nuance as nu,precision,response,training,wave


class VowelResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        fixture.build(root/"procedure")
        cls.store = training.load_corpus(root/"procedure",checks.recipe("fixture"),controls_only=True)
        cls.device = torch.device("cpu")
        cls.train = study.Panel(cls.store,"train",cls.device)
        cls.valid = study.Panel(cls.store,"valid",cls.device)
        cls.source = nu.Motion(nu.Structure(32,1)).eval().requires_grad_(False)
        cls.decoder = wave.Generator(wave.FilterConfig(32,1,1)).eval().requires_grad_(False)

    @classmethod
    def tearDownClass(cls):
        cls.store.features._mmap.close()
        cls.temp.cleanup()
        torch.set_num_threads(cls.previous)

    def test_known_harmonic_measurements(self):
        # Check the differentiable meter against independent NumPy analysis in dB.
        t = np.arange(nu.HOLD*HOP)/SR
        rng = np.random.default_rng(1460)
        x = (.14*np.sin(2.*np.pi*220.*t)+.025*rng.standard_normal(len(t))).astype("float32")
        p = ac.analyze(x,version=ac.REFINED)
        self.assertGreater(float(p[6:-6,ac.STRENGTH].min()),.99)
        meter = render_motion.Meter()
        controls = torch.from_numpy(p)[None]
        a = meter.actual(controls)
        b = meter.generated(torch.from_numpy(x)[None],controls[...,ac.PITCH:ac.PITCH+1])
        for y,z in zip(a,b,strict=True):
            self.assertLess(float(abs(y[:,6:-6]-z[:,6:-6]).mean()),.025)

    def test_zero_filter_preserves_latent_and_balanced_energy(self):
        p,color,guide = self.train.get([0,1])
        net = response.Response(response.Structure())
        raw = torch.randn(2,nu.HOLD,nu.C).clamp(-4.,4.)
        torch.testing.assert_close(net(raw,guide,color),raw,rtol=0.,atol=0.)
        frontend = render_motion.Acoustic()
        output = frontend.controls(p,raw)
        torch.testing.assert_close(torch.exp(output[...,ac.BANDS]*10.).sum(-1),
                                   torch.exp(output[...,ac.LEVEL]*10.),rtol=1.e-5,atol=1.e-8)
        base = p[0].numpy().copy()
        base[:,ac.ACTIVE] = 1.
        x = balance.match(base,"partial")
        amount = .5*((p[0,:,ac.STRENGTH:ac.STRENGTH+1]-.65)/.3).clamp(0.,1.)
        b = render_motion.align(p[0,:,ac.BANDS],p[0,:,ac.ENV],amount,frontend.basis,frontend.groups)
        np.testing.assert_allclose(x[:,ac.BANDS],b.detach().numpy(),atol=1.e-6)
        spec = dict(flow="a",solver=5,balance="partial",structure=vars(net.structure),data="b",partition="c")
        meta = dict(nuance=dict(sha256="a",steps=5,amount=1.,gain="joint"),
                    band_balance="partial",data="b",partition="c")
        response.checked(spec,net.state_dict(),meta)
        with self.assertRaises(ValueError):
            response.checked(dict(spec,solver=6),net.state_dict(),meta)

    def test_only_response_receives_gradients(self):
        self.assertFalse(self.train.base.indices&self.valid.base.indices)
        with self.assertRaises(ValueError):
            self.valid.draw(np.random.default_rng(732),2)
        system = study.System(self.decoder,self.source,self.device,2)
        for mode in ("control","wave"):
            net = response.Response(response.Structure(True))
            items = self.train.draw(np.random.default_rng(732),4)
            a,b = system.measure(net,items,precision.generator(self.device,312,1,4),objective=mode)
            cost = system.meter.error(a,b)
            cost.backward()
            self.assertGreater(float(net.shared.grad.abs().sum()),1.e-6)
            for p in net.parameters():
                self.assertTrue(p.grad.isfinite().all())
            for frozen in (self.decoder,self.source):
                self.assertTrue(all(p.grad is None for p in frozen.parameters()))
            observed = study.evaluate(system,net,self.valid,4)
            self.assertGreater(observed["score"],0.)
            with self.assertRaises(ValueError):
                study.evaluate(system,net,self.train,4)
