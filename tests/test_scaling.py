from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import scale_holdout
from tests.test_tract import field, references
from utvocal import vowel_profile as vp
from utvocal.joint import profile, scaling as sc, tract as tr


class ScaledProfile(unittest.TestCase):
    def setUp(self):
        self.field = field()
        self.atlas = sc.Atlas.from_field(self.field, "a"*64)
        self.estimator = sc.Estimator(self.field, self.atlas)
        self.sha = "b"*64
        self.refs = references()

    def test_atlas_roundtrip_and_interpolation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"atlas.json"
            self.atlas.save(path)
            value = sc.Atlas.load(path)
            np.testing.assert_array_equal(self.atlas.shapes, value.shapes)
            self.assertFalse(value.shapes.flags.writeable)
            with self.assertRaises(FileExistsError):
                value.save(path)
        n = np.array([36., 43.5, 84.])
        i = np.arange(3)
        observed = self.atlas.read(n, i)
        a = self.atlas.shapes
        np.testing.assert_allclose(observed, np.stack([a[0, 0], .5*(a[7, 1]+a[8, 1]), a[-1, 2]]))
        with self.assertRaises(ValueError):
            sc.Atlas(np.ones_like(a), {})
        with self.assertRaises(ValueError):
            sc.Estimator(self.field, self.atlas, regularization=-1)

    def test_scale_search_consistent_with_single_register(self):
        proto = self.atlas.shapes[25]
        x = vp.warp(proto, 1.5)*1.2
        stretch, contrast = sc.estimate(x, proto)
        a, b, _ = vp.estimate(x, proto)
        self.assertAlmostEqual(stretch, a)
        self.assertAlmostEqual(contrast, b)
        self.assertLess(abs(stretch-1.5), .05)
        # A contrast-only fit is invariant to one shared, arbitrary channel response.
        channel = np.random.default_rng(17).normal(0., .1, 32)
        np.testing.assert_allclose(sc.estimate(x, proto, contrasts=True),
                                   sc.estimate(x+channel, proto, contrasts=True), atol=1.e-6)

    def test_shrinkage_and_fallback_preserve_the_existing_code(self):
        for n in (1, 2, 5):
            refs = [replace(r, envelope=self.field.predict(r.midi, i)) for i, r in enumerate(self.refs[:n])]
            plain = profile.Profile.fit(self.field, self.sha, refs)
            chosen, choice = self.estimator.choose(refs, self.sha)
            self.assertFalse(choice["scaled"])
            # Centering a second time can change cancellation at machine zero.
            np.testing.assert_allclose(plain.code, chosen.code, atol=1.e-12)
            self.assertEqual(len(choice["withheld_db"]), n if n > 2 else 0)
        with self.assertRaises(ValueError):
            self.estimator.fit([refs[0]], self.sha)
        with self.assertRaises(ValueError):
            self.estimator.fit(refs+[refs[0]], self.sha)

    def test_extreme_synthetic_shift_generalizes_to_hidden_vowel(self):
        proto = self.atlas.shapes[24]
        x = vp.warp(proto, 1.5)
        refs = [replace(r, midi=60., envelope=x[i]) for i, r in enumerate(self.refs)]
        # This is a mathematical sanity check, not a real-voice threshold.
        for i in range(5):
            source = [r for j, r in enumerate(refs) if j != i]
            old = profile.Profile.fit(self.field, self.sha, source)
            new, info = self.estimator.choose(source, self.sha)
            self.assertTrue(info["scaled"])
            self.assertEqual(new.coverage[i], 0)
            def error(p):
                return abs(self.field.predict(60., i, p.code)-x[i]).mean()
            self.assertLess(error(new), error(old))
            shuffled, _ = self.estimator.choose(reversed(source), self.sha)
            np.testing.assert_array_equal(new.code, shuffled.code)

    def test_register_omission_before_inference(self):
        data = {(s, i, r.vowel):replace(r, source=f"{s}-{i}-{r.vowel}") for s in range(3) for i in range(4)
                for r in self.refs}
        trimmed = scale_holdout.support(data, 2, 0, "i")
        self.assertEqual(len(trimmed), 12)
        self.assertNotIn("i", [r.vowel for r in trimmed])
        self.assertTrue(all(r.source.startswith("2-") and not r.source.startswith("2-0-") for r in trimmed))
        data[1, 0, "i"] = data[2, 1, "o"]
        with self.assertRaises(ValueError):
            scale_holdout.support(data, 2, 0, "i")
