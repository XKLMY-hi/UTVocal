import unittest

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.factorial_pitch import fixture, PEAKS
from utvocal.analysis_v2 import (ACTIVE, BANDS, CHANNELS, ENV, KNOTS, LEVEL, PITCH,
                                STRENGTH, analyze)
from utvocal.dsp import HOP, SR
from utvocal.v2 import EditableCodec, ModelConfig, interpolate


class AnalysisTests(unittest.TestCase):
    def test_pitch_calibration_and_chunking(self):
        t = np.arange(int(SR*.4))/SR
        for hz in [70., 110., 220., 441., 746., 1200.]:
            x = .19*np.cos(2*np.pi*t*hz)+.34*np.sin(4*np.pi*t*hz)
            a = analyze(x)
            self.assertEqual(a.shape, (len(x)//HOP, CHANNELS))
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(analyze(x, chunk=11), a, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(a[5:-5, PITCH], 1200*np.log2(hz/440), atol=.75)
            self.assertTrue((a[5:-5, STRENGTH] == 1).all())
            rms = np.sqrt(np.exp(a[:, BANDS]*10).sum(1))
            np.testing.assert_allclose(rms, np.exp(a[:, LEVEL]*5), atol=5e-6)
            self.assertEqual(len(KNOTS), 32)
            np.testing.assert_allclose(a[:, ENV].max(1), 0.)

    def test_silence_noise_material(self):
        for x in (np.zeros(SR), np.random.default_rng(23).normal(size=SR)):
            out = analyze(x)
            self.assertTrue(np.isfinite(out).all())
            self.assertFalse(out[:, ACTIVE].any())
            self.assertFalse(out[:, STRENGTH].any())
        tone = np.sin(2*np.pi*200*np.arange(SR)/SR)
        self.assertFalse(analyze(tone, "material")[:, STRENGTH].any())
        with self.assertRaises(ValueError):
            analyze(tone[:-1])
        with self.assertRaises(ValueError):
            analyze(tone, "voice")
        with self.assertRaises(ValueError):
            analyze(np.full(SR, np.nan))


class CodecTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9)
        self.model = EditableCodec(ModelConfig(width=48, depth=2, encoder_depth=1))

    def test_interpolation_and_same_hz(self):
        x = torch.tensor([[[3., 2., -1.]]])
        f = torch.tensor([120., 320., 800.])
        pos = torch.tensor([[[90., 120., 220., 400., 960.]]])
        torch.testing.assert_close(interpolate(x, f, pos), torch.tensor([[[3., 3., 2.5, 1.5, -1.]]]))
        wave = fixture(220, PEAKS[0], -4, 423)
        p = torch.from_numpy(analyze(wave))[None]
        hz = torch.full_like(p[..., :1], 180.)
        lo = self.model.carrier.profile(p, hz)
        hi = self.model.carrier.profile(p, 2*hz)
        torch.testing.assert_close(lo[..., 1::2], hi[..., :40])

    def test_pitch_injection_and_mask(self):
        wave = torch.from_numpy(fixture(220, PEAKS[1], -8, 13))[None]
        p = torch.from_numpy(analyze(wave[0].numpy()))[None]
        p[..., STRENGTH] = p[..., ACTIVE] = 1.
        z = self.model.encode(wave, p)
        self.assertEqual(z.shape, (1, p.shape[1]//4, 32))
        noise = torch.randn_like(wave)
        other = p.clone()
        other[..., PITCH] += 451.
        torch.testing.assert_close(self.model.encode(wave, other), z)
        spec = self.model.residual(z, p, noise)
        torch.testing.assert_close(self.model.residual(z, other, noise), spec)
        self.assertEqual(spec[..., :117].count_nonzero().item(), 0)
        shifted = self.model.render(spec, other, torch.full_like(p[..., :1], 0.))
        hz = track(shifted[0].detach().numpy())
        self.assertTrue(np.all(abs(hz-440.) < 2.))

    def test_material_path_and_finite_gradients(self):
        wave = torch.from_numpy(fixture(270, PEAKS[0], -8, 3))[None]
        p = torch.from_numpy(analyze(wave[0].numpy(), "material"))[None]
        z = self.model.encode(wave, p)
        noise = torch.randn_like(wave)
        y = self.model.decode(z, p, noise)
        y2 = self.model.decode(z, p, noise, torch.full_like(p[..., :1], -1200.))
        torch.testing.assert_close(y, y2)
        self.assertGreater(float(y.abs().max().detach()), .01)
        (y-wave).square().mean().backward()
        for name, t in self.model.named_parameters():
            self.assertIsNotNone(t.grad, name)
            self.assertTrue(torch.isfinite(t.grad).all(), name)
