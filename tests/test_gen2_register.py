import unittest

import numpy as np

from utvocal.gen2 import voiceprint as vp, register


class RegisterEvidence(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(332)
        self.rng = rng
        self.voice = vp.Voiceprint(bytes(32), rng.normal(0, 0.08, vp.SHAPE))
        self.v = np.arange(5)
        self.p = np.array([53, 58, 59, 61, 64])
        self.e = np.zeros(5)
        self.ids = np.array(["aa", "b", "cc", "d", "ee"])
        self.data = (self.v, self.p, self.e, self.ids)

    def test_single_layer_changes_no_observed_color(self):
        result = register.refine(self.voice, *self.data)
        before = vp.basis(self.v, self.p, self.e) @ self.voice.coefficients
        for pitch in (42, 61, 72, 81):
            # Only the speaker correction is constant. The shared prior still varies.
            after = vp.basis(self.v, pitch, self.e) @ result.coefficients
            np.testing.assert_allclose(before, after, atol=2e-7)
        self.assertEqual(len(result.dumps()), vp.SIZE)
        self.assertEqual(result.prior_id, self.voice.prior_id)

    def test_multi_register_retains_observed_variation(self):
        v = np.tile(self.v, 3)
        evidence = (v, np.repeat([48, 62, 78], 5), np.zeros_like(v), np.arange(len(v)))
        updated = register.refine(self.voice, *evidence, uncertainty=1e-4)
        x = vp.basis(*evidence[:3])
        np.testing.assert_allclose(
            x @ updated.coefficients, x @ self.voice.coefficients, atol=2e-6
        )
        self.assertFalse(
            np.allclose(x[:5] @ updated.coefficients, x[-5:] @ updated.coefficients)
        )
        np.testing.assert_allclose(updated.coefficients[10:15], 0, atol=1e-7)

    def test_independent_effort_axis(self):
        v = np.tile(self.v, 2)
        evidence = (v, np.full(10, 61), np.repeat([-1.0, 1.0], 5), np.arange(10))
        out = register.refine(self.voice, *evidence, uncertainty=1e-4)
        x = vp.basis(*evidence[:3])
        np.testing.assert_allclose(
            x @ out.coefficients, x @ self.voice.coefficients, atol=2e-6
        )
        a, b = [vp.basis(self.v, p, -1.0) @ out.coefficients for p in (57, 75)]
        np.testing.assert_allclose(a, b, atol=2e-7)

    def test_response_preserves_weighted_mean_even_with_duplicates(self):
        v = np.tile(self.v, 4)
        p = self.rng.uniform(48, 76, len(v))
        e = self.rng.uniform(-1, 1, len(v))
        clips = np.arange(len(v))
        response = self.rng.normal(0, 0.03, (5, 32))
        adjusted = register.refine(self.voice, v, p, e, clips, response=response)
        x = vp.basis(v, p, e)
        for k in self.v:
            h = x[v == k].mean(0)
            np.testing.assert_allclose(
                h @ adjusted.coefficients, h @ self.voice.coefficients, atol=2e-7
            )
        ix = np.r_[np.arange(len(v)), 1, 1, 3, 7]
        repeat = register.refine(
            self.voice, v[ix], p[ix], e[ix], clips[ix], response=response
        )
        np.testing.assert_allclose(
            repeat.coefficients, adjusted.coefficients, atol=2e-7
        )

    def test_direction_and_missing_vowels(self):
        v = np.array([2])
        p = np.array([54.0])
        x = vp.basis(v, p, 0.0)
        a = (x @ self.voice.coefficients)[0, :32]
        a -= a.mean()
        resp = np.zeros((5, 32))
        resp[2] = a

        def make(amount):
            color = register.refine(
                self.voice, v, p, [0.0], ["voice"], response=resp, retention=amount
            )
            y = (vp.basis(v, 72, 0.0) - x) @ color.coefficients
            return np.linalg.norm(y)

        self.assertLess(make(1), 0.1 * make(0))
        self.assertIs(register.refine(self.voice, *self.data, amount=0.0), self.voice)

    def test_reject_invalid_input(self):
        for kwargs in (
            dict(retention=np.nan),
            dict(uncertainty=0),
            dict(amount=-1),
            dict(response=np.zeros((4, 32))),
            dict(response=np.full((5, 32), np.inf)),
        ):
            with self.assertRaises(ValueError):
                register.refine(self.voice, *self.data, **kwargs)
        for value in (["", "b", "c", "d", "e"], self.ids[1:], np.full(5, np.nan)):
            with self.assertRaises(ValueError):
                register.refine(self.voice, self.v, self.p, self.e, value)
        for v in ([-1], [5], [2.5], []):
            with self.assertRaises(ValueError):
                register.refine(self.voice, v, [60], [0.0], ["abc"])


if __name__ == "__main__":
    unittest.main()
