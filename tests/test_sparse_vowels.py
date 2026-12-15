import unittest
from itertools import combinations

import numpy as np

from experiments import missing_vowel as mv, sparse_vowels as sv
from utvocal.timbre import centered
from utvocal.vowel_prior import VowelPrior, VOWELS


class SparseVowelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1023)
        self.notes = [48, 51, 54]
        self.data = rng.normal(size=(7, 3, 5, 32))*.08+rng.normal(size=(7, 1, 1, 32))*.13
        self.model = VowelPrior(self.notes, self.data[4:])

    def test_compressed_moments_match_every_leave_one_out_mask(self):
        cal = self.data[4:]
        r, q = np.where(~np.eye(len(self.notes), dtype=bool))
        for n in range(1, 5):
            a = b = 0.
            for i, x in enumerate(cal):
                d = centered(x)-centered(np.delete(cal, i, axis=0).mean(0))
                for v in range(5):
                    for mask in combinations([k for k in range(5) if k != v], n):
                        ref = d[r][:, mask].mean(1)
                        a += (ref*d[q, v]).sum()
                        b += (ref*ref).sum()
            self.assertAlmostEqual(self.model.gain(n), min(max(a/b, 0.), 1.))
        self.assertAlmostEqual(self.model.gain(4), mv.coefficient(cal))

    def test_original_four_vowel_and_population_baselines_match(self):
        _, expected = mv.predict(self.data[:4], self.data[4:])
        for method, source in (("fixed", "fitted"), ("pooled", "fitted"),
                               ("population", "population")):
            got = sv.predict(self.model, self.data[:4], 4, method)
            self.assertEqual(got.shape, (1, 4, 3, 3, 5, 32))
            np.testing.assert_allclose(got[0], expected[source], atol=1e-12)

    def test_support_order_gain_and_no_hidden_input(self):
        x = self.data[0, 0, :2].copy()
        y = self.model.predict(x, "ai", 48, "o", 49.5)
        self.assertEqual(y.shape, (32,))
        self.assertAlmostEqual(y.max(), 0.)
        z = self.model.predict(x[::-1]+np.array([[.1], [-.7]]), "ia", 48, "o", 49.5)
        np.testing.assert_allclose(y, z, atol=1e-12)
        # Alter the omitted vowel and every other register. They must have no effect.
        data = self.data[:4].copy()
        data[0, 1:] = .2
        data[0, :, 4] = .7
        changed = sv.predict(self.model, data, 2, "ridge")
        ref = sv.predict(self.model, self.data[:4], 2, "ridge")
        self.assertEqual(len(changed), 6)
        np.testing.assert_array_equal(changed[:, 0, 0, :, 4], ref[:, 0, 0, :, 4])

    def test_additive_identity_is_recovered_without_a_pitch_imprint(self):
        cal = self.data[:1]+self.data[:, :1, :1]
        model = VowelPrior(self.notes, cal[4:])
        for n in range(1, 5):
            pred = sv.predict(model, cal[:4], n, "ridge")
            out = sv.score(pred, cal[:4])
            for k in ("db", "source_sd_db"):
                self.assertLess(out[k].max(), 1e-8)
            self.assertGreater(out["gallery_sd_db"].min(), 0.)
            self.assertTrue((out["voice"] == 1).all())
            self.assertTrue((out["vowel"] == 1).all())

    def test_sparse_contract_and_degenerate_calibration(self):
        m = VowelPrior(self.notes, np.zeros_like(self.data))
        np.testing.assert_array_equal(m.predict(np.zeros((1, 32)), "u", 49, "i", 53), 0.)
        for seen, target in [("au", "u"), ("x", "o"), ("", "a"), ("ii", "a"),
                             ("a", "o "), (VOWELS, "a")]:
            with self.assertRaises(ValueError):
                self.model.weights(seen, target)
        for note in (47., np.nan, 54.01):
            with self.assertRaises(ValueError):
                self.model.templates(note)
        with self.assertRaises(ValueError):
            self.model.predict(self.data[0, 0], "ai", 49, "o", 51)
        with self.assertRaises(ValueError):
            VowelPrior([48, 48, 51], self.data)
        with self.assertRaises(ValueError):
            VowelPrior(self.notes, self.data[:2])
