import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments import texture_transfer as transfer
from utvocal import texture
from utvocal.dsp import HOP, SR


class TextureTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.tensor(np.sin(np.arange(SR+13)*2*np.pi*254/SR)*.2, dtype=torch.float32)[None]
        self.q = torch.ones((1, 201), dtype=torch.float32)
        self.parameters = np.zeros(texture.COUNT), np.ones(texture.COUNT)

    def test_inverse_interpolation_and_regression(self):
        rng = np.random.default_rng(1610)
        forward, back = texture.matrices()
        np.testing.assert_allclose(forward.sum(0), 1.)
        np.testing.assert_allclose(back.sum(0), 1.)
        tones = rng.normal(size=(120, texture.COUNT))
        bias = rng.normal(size=texture.COUNT)
        for method in ("local", "scalar"):
            a, b = texture.fit(tones, bias+.35*tones, method)
            np.testing.assert_allclose(a, bias-bias.mean(), atol=1.e-10)
            np.testing.assert_allclose(b, .35, atol=1.e-10)
        with self.assertRaises(ValueError):
            texture.fit(tones, tones, "new")

    def test_local_control_and_duration(self):
        for kind in texture.EXCITATIONS:
            model = texture.Texture(*self.parameters, excitation=kind)
            self.assertTrue(torch.equal(model(self.x, self.q*0.), self.x))
            y = model(self.x, self.q*.5)
            self.assertEqual(y.shape, self.x.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertFalse(torch.equal(y, self.x))
            self.assertTrue(torch.equal(y, model(self.x, self.q*.5)))
            self.assertFalse(torch.equal(y, model(self.x, self.q*.5, seed=39)))
            amount = self.q*.5
            amount[:, 130:] = 0.
            local = model(self.x, amount)
            self.assertTrue(torch.equal(y[:, :129*HOP], local[:, :129*HOP]))
            self.assertTrue(torch.equal(self.x[:, 131*HOP:], local[:, 131*HOP:]))
            wave = self.x.clone()
            wave[:, 50*HOP:59*HOP] = 0.
            self.assertFalse(model(wave, self.q)[:, 50*HOP:59*HOP].any())

    def test_reject_bad_curve_and_restore_json(self):
        model = texture.Texture(*self.parameters)
        for bad in (self.q[:, :-1], -self.q, self.q+1., self.q*float("nan")):
            with self.assertRaises(ValueError):
                model(self.x, bad)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"effect.json"
            model.save(path, {"source":"demo"})
            with self.assertRaises(FileExistsError):
                model.save(path, {})
            restored, proof = texture.Texture.load(path)
            self.assertEqual(proof, {"source":"demo"})
            torch.testing.assert_close(model(self.x, self.q), restored(self.x, self.q))

    def test_controls_are_independent_of_global_level(self):
        x = self.x[:, :SR]
        model = texture.Texture(*self.parameters)
        torch.testing.assert_close(model.descriptors(x), model.descriptors(x*.5))
        torch.testing.assert_close(model(x, self.q[:, :-1]), model(x*.5, self.q[:, :-1])*2.)
        a = transfer.shape(x[:, :transfer.vq.CLIP].numpy())
        b = transfer.shape(x[:, :transfer.vq.CLIP].numpy()*.5)
        np.testing.assert_allclose(a, b, atol=1.e-6)

    def test_gallery_matches_condition_and_counts_missing_pitch(self):
        keys = [(s, r, v) for s in (1, 2, 3) for r in ("Low", "Mid") for v in "aiu"]
        groups = transfer.reference_groups(keys)
        x = np.eye(len(keys))
        ok = transfer.distances(x, x, groups)
        np.testing.assert_array_equal(ok["top1"], 1.)
        np.testing.assert_array_equal(ok["vowel"], 1.)
        pitch = np.array([[220., 220., np.nan, 220.]])
        score = transfer.pitch_result(np.array([[np.nan, 440., 220., 220.]]), pitch)
        self.assertEqual(score["followed"][0], 1)
        self.assertEqual(score["frames"][0], 3)
        self.assertEqual(score["octaves"][0], 1)
