import unittest

import numpy as np
import torch

from utvocal.gen2 import envelope_fit as fit
from utvocal.gen2 import resonance as res
from utvocal.gen2 import singing, timbre, voiceprint as vp


class EnvelopeTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.prior = rng.normal(0.0, 0.04, vp.SHAPE)
        self.enc = vp.Encoder(self.prior)
        self.v = np.arange(20) % 5
        self.key = rng.uniform(48, 76, len(self.v))
        self.effort = rng.uniform(-1, 1, len(self.v))
        self.color = rng.normal(0, 0.1, (len(self.v), timbre.DIM))
        self.clips = np.arange(len(self.v)) // 6
        self.data = (self.v, self.key, self.effort, self.color, self.clips)
        self.costs = np.ones((3, 7))

    def test_no_extra_direction_matches_ordinary_fit(self):
        ridge = np.tile([0.035, 0.42, 1.8, 4.2, 1.3, 3.0, 1.3], (3, 1))
        expected = self.enc.fit(*self.data)
        out = fit.fit(self.enc, *self.data, penalties=ridge)
        # The removed DC mode cannot affect normalized spectra.
        x = vp.basis(self.v, self.key, self.effort)
        np.testing.assert_allclose(
            timbre.normalize(x @ out.coefficients),
            timbre.normalize(x @ expected.coefficients),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            out.coefficients[:, 32:], expected.coefficients[:, 32:]
        )
        self.assertEqual(out.prior_id, expected.prior_id)
        self.assertEqual(out.dumps(), vp.Voiceprint.loads(out.dumps()).dumps())

    def test_aliases_and_order_do_not_change_votes(self):
        expected = fit.fit(self.enc, *self.data, penalties=self.costs, shift_cost=0.5)
        idx = np.tile(np.arange(len(self.v))[::-1], 3)
        out = fit.fit(
            self.enc, *(z[idx] for z in self.data), penalties=self.costs, shift_cost=0.5
        )
        np.testing.assert_allclose(out.coefficients, expected.coefficients, atol=1e-7)

    def test_missing_vowel_can_share_either_displacement(self):
        d, _ = res.directions()
        basis = vp.basis(np.arange(5), 65, 0)
        pri = basis @ self.enc.prior
        for scale in (0.035, -0.035):
            ref = pri.copy()
            ref[:, :32] += scale * (pri[:, :32] @ d)
            inputs = (np.arange(4), [65] * 4, [0] * 4, ref[:4], np.arange(4))
            basic = fit.fit(self.enc, *inputs, penalties=self.costs)
            shared = fit.fit(self.enc, *inputs, penalties=self.costs, shift_cost=0.001)

            def loss(a):
                pred = timbre.normalize(pri + basis @ a.coefficients)
                return np.linalg.norm(pred[4, :32] - timbre.normalize(ref)[4, :32])

            self.assertLess(loss(shared), loss(basic))

    def test_joint_solution_matches_direct_augmented_regression(self):
        # With equal penalties across modes solve all coefficients plus one
        # displacement explicitly, then apply the same smooth displacement bound.
        gram, rhs = fit._statistics(self.enc, *self.data)
        d, _ = res.directions()
        tangent = self.enc.prior[:, :32] @ d
        a = gram + np.eye(vp.ROWS)
        y = rhs - rhs.mean(1, keepdims=True)
        # Eliminate the independent columns from the augmented least squares.
        v = np.linalg.solve(a, y)
        mass = gram @ tangent
        s = np.sum(tangent * (y - gram @ v)) / (
            0.8 + np.sum(tangent * (mass - gram @ np.linalg.solve(a, mass)))
        )
        s = 0.08 * np.tanh(s / 0.08)
        expected = np.linalg.solve(a, y - s * mass) + s * tangent
        out = fit.fit(self.enc, *self.data, penalties=self.costs, shift_cost=0.8)
        np.testing.assert_allclose(out.coefficients[:, :32], expected, atol=2e-7)

    def test_bad_costs_and_invalid_inputs_are_rejected(self):
        for costs in (
            np.zeros_like(self.costs),
            np.eye(7),
            -self.costs,
            self.costs * np.nan,
        ):
            with self.assertRaises(ValueError):
                fit.fit(self.enc, *self.data, penalties=costs)
        for cost in (0.0, np.nan, np.inf, -1.0, True):
            with self.assertRaises(ValueError):
                fit.fit(self.enc, *self.data, penalties=self.costs, shift_cost=cost)
        with self.assertRaises(ValueError):
            fit.fit(self.enc, self.v[:-1], *self.data[1:], penalties=self.costs)
        with self.assertRaises(ValueError):
            fit.fit(
                self.enc, np.full_like(self.v, 5), *self.data[1:], penalties=self.costs
            )


class SustainTest(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(766)
        self.base = singing.SingingModel(16, np.zeros(vp.SHAPE), width=8).eval()
        self.safe = res.StabilizedSinging(
            self.base, 3, displacement=0.4, shape=0.2, band=0.3
        )
        self.x = torch.zeros((1, 9, 16))
        self.x[..., 0] = self.x[..., 3] = self.x[..., -1] = 1
        self.x[..., -5:-3] = 1
        self.x[0, 0, 0] = 0
        self.x[0, 1, 1] = 1
        self.x[0, 2, 3] = 0
        self.x[0, 3, -5] = 0
        self.x[0, 4, -4] = 0
        self.b = torch.tensor(
            vp.basis(np.zeros((1, 9), int), 64, 0), dtype=torch.float32
        )
        self.c = 0.05 * torch.randn((1, *vp.SHAPE), generator=self.rng)

    def test_zero_settings_and_inactive_regions_are_exact(self):
        baseline = self.base(self.x, self.b, self.c)
        disabled = res.StabilizedSinging(self.base, 3)
        self.assertTrue(torch.equal(baseline, disabled(self.x, self.b, self.c)))
        y = self.safe(self.x, self.b, self.c)
        self.assertTrue(torch.equal(y[:, :5], baseline[:, :5]))
        self.assertFalse(torch.equal(y[:, 5:], baseline[:, 5:]))
        self.assertTrue(torch.equal(y[..., :2], baseline[..., :2]))
        self.assertTrue(torch.equal(y[..., 46:], baseline[..., 46:]))
        torch.testing.assert_close(
            y[..., 2:34].mean(-1), baseline[..., 2:34].mean(-1), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            torch.exp(10 * y[..., 34:46]).sum(-1), torch.ones_like(y[..., 0])
        )

    def test_voice_mix_is_equivalent_to_the_same_blend(self):
        voices = torch.stack([self.c, -self.c], 1)
        shares = torch.tensor([0.25, 0.75]).expand(1, 9, 2)
        mixed = self.safe(self.x, self.b, voices, shares)
        torch.testing.assert_close(mixed, self.safe(self.x, self.b, -0.5 * self.c))

    def test_stable_gradients_on_a_featureless_vowel(self):
        codes = torch.zeros_like(self.c, requires_grad=True)
        y = self.safe(self.x, self.b, codes)
        y[..., 2:46].square().sum().backward()
        self.assertTrue(torch.isfinite(codes.grad).all())

    def test_validate_and_detrend(self):
        with self.assertRaises(ValueError):
            res.StabilizedSinging(self.base, 3, shape=0.7, displacement=0.6)
        with self.assertRaises(ValueError):
            res.sustain_gate(self.x, 9)
        d, p = res.directions()
        ones = np.ones(len(res.KNOTS))
        tilt = np.log(res.KNOTS)
        np.testing.assert_allclose(ones @ d, 0, atol=1e-12)
        for q in (ones, tilt):
            np.testing.assert_allclose(q @ p, 0, atol=1e-12)
            np.testing.assert_allclose(d @ q, 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
