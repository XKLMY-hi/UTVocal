import dataclasses
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments import score_power, train_latent, train_upper, upper_data
from utvocal import analysis_v2 as ac, latent, upper_pitch as up, upper_prior as prior
from utvocal.dsp import HOP, SR
from utvocal.v2 import EditableCodec, ModelConfig


class PowerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = EditableCodec(ModelConfig(width=16, depth=1, encoder_depth=1, latent=24,
                                               tokens_per_block=4, synthesis="anchored"))
        self.net = prior.Prior(prior.Config(width=16, depth=1))
        self.p = torch.zeros(2, 40, ac.CHANNELS)
        self.p[..., ac.ACTIVE] = 1.
        self.p[..., ac.STRENGTH] = .8
        self.p[:, :6, ac.STRENGTH] = 0.
        self.p[..., ac.BANDS] = -1.
        x = latent.condition(self.p)
        self.data = torch.cat((x, prior.gate(x)*torch.linspace(0, 1, 5)), -1)

    def test_statistics_estimator_and_pitch_blindness(self):
        self.net.normalize(self.data, chunk=1)
        torch.testing.assert_close(self.net.fraction, torch.linspace(0, 1, 5))
        torch.testing.assert_close(self.net.predict(self.p, constant=True), self.data[..., -5:])
        y = self.net.predict(self.p)
        self.p[..., ac.PITCH] = 1891.
        self.assertTrue(torch.equal(y, self.net.predict(self.p)))
        self.assertTrue((y[:, :6] == 0.).all() and y.min() >= 0. and y.max() <= .8)
        with self.assertRaises(ValueError):
            self.net.normalize(self.data[..., :-1])
        with self.assertRaises(ValueError):
            self.net.normalize(self.data*0.)
        broken = self.data.clone()
        broken[..., -1] = 1.
        with self.assertRaises(ValueError):
            self.net.normalize(broken)

    def test_label_geometry_and_correspondence(self):
        n = 40*HOP
        signal = torch.sin(torch.arange(n)*(2*np.pi*440*20/SR))
        x = latent.condition(self.p)[0]
        y = upper_data.checked_labels(signal, self.p[0], x)
        self.assertEqual(y.shape, (40, 5))
        self.assertGreater(y[15:25, 1].mean(), .7)
        self.assertTrue((y[:6] == 0.).all())
        with self.assertRaises(ValueError):
            upper_data.checked_labels(signal, self.p[0], x+1.)

    def test_harmonic_windows_are_chosen_on_the_recording(self):
        p = self.p[0].clone().numpy()
        p[:, ac.STRENGTH] = 1.
        p[:4, ac.STRENGTH] = 0.
        t = np.arange(40*HOP)/SR
        x = np.sin(2*np.pi*20*440*t)
        keep = score_power.eligible(p)
        self.assertFalse(keep[0])
        self.assertTrue(keep[1:].all())
        curve = p[:, ac.PITCH]
        a, _ = score_power.concentration(x, curve, keep)
        b, _ = score_power.concentration(x, curve+40, keep, chunk=2)
        self.assertGreater(score_power.error(a, b, keep)["error"], .9)
        c, power = score_power.concentration(x*0., curve, keep)
        self.assertEqual(power.sum(), 0.)
        self.assertEqual(score_power.error(a, c, keep)["n"], int(keep.sum()))
        with self.assertRaises(ValueError):
            score_power.concentration(x[:-1], curve, keep)

    def test_fraction_rendering_support_and_pitch(self):
        p = self.p
        target = p[..., ac.PITCH:ac.PITCH+1]
        tone = self.net.predict(p)
        src = self.model.spectrum(torch.randn(2, 40*HOP))*.001
        dry = prior.apply(self.model, p, src, target, tone*0.)
        self.assertTrue(torch.equal(dry, src))
        a = prior.apply(self.model, p, src, target, tone)
        b = prior.apply(self.model, p, src, target+100., tone)
        self.assertTrue(torch.equal(src[:, :6], a[:, :6]))
        self.assertTrue(torch.equal(src[..., :ac.LIMITS[up.FIRST]], b[..., :ac.LIMITS[up.FIRST]]))
        self.assertTrue(torch.equal(src[..., ac.LIMITS[up.LAST]:], b[..., ac.LIMITS[up.LAST]:]))
        self.assertGreater((a-b).abs().max(), .01)
        self.assertTrue(torch.isfinite(a).all())
        with self.assertRaises(ValueError):
            prior.apply(self.model, p, src, target, tone[..., :-1])

    def test_fixed_training_and_reloading(self):
        config = prior.Config(width=16, depth=1)
        options = train_latent.Options(steps=12, batch=2, warmup=1)
        model, log = train_upper.fit(self.data, config, options, "cpu", interval=2)
        self.assertLess(log[-1]["loss"], log[0]["loss"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"power.pt"
            model.save(path, dict(codec="target"))
            codec = SimpleNamespace(device="cpu", checkpoint="target")
            restored, _ = prior.Prior.load(path, codec)
            self.assertTrue(torch.equal(restored.predict(self.p), model.predict(self.p)))
            codec.checkpoint = "different"
            with self.assertRaises(ValueError):
                prior.Prior.load(path, codec)
            with self.assertRaises(ValueError):
                dataclasses.replace(config, depth=100)
