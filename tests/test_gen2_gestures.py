"""A voiced articulation is never an event, a key change or a gain setting."""

import unittest

import numpy as np
import torch

from utvocal.gen2 import gestures as gs
from utvocal.gen2 import timbre


class TestGestures(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            self.model = gs.GestureField(2, 16).eval()
        self.notes = np.repeat(np.arange(4), 100)
        self.on = np.ones(len(self.notes), bool)
        self.on[100:120] = False
        self.t = np.tile((np.arange(100) + 0.5) / 100.0, 4)
        self.vowel = [0, 2, 4, -1]
        self.keys = [62, 67, 69, 64]
        rng = np.random.default_rng(3)
        self.x = timbre.normalize(rng.normal(0.0, 0.12, (len(self.t), 48)))

    def apply(self, flags):
        return gs.apply(
            self.model, self.x, self.notes, self.on, self.t, self.vowel, self.keys, flags
        )

    def test_written_key_range_and_closed_gate(self):
        selected = gs.by_key(self.keys, 67, 69, 0, amount=0.8)
        self.assertEqual(tuple(q.note for q in selected), (1, 2))
        z = self.apply(selected)
        changed = (z != self.x).any(1)
        self.assertEqual(set(self.notes[changed]), {1, 2})
        self.assertFalse(changed[~self.on].any())
        np.testing.assert_array_equal(self.apply([]), self.x)
        np.testing.assert_array_equal(self.apply([gs.Gesture(0, 0, 0.0)]), self.x)
        np.testing.assert_allclose(z[:, :32].mean(1), 0.0, atol=1.0e-6)
        np.testing.assert_allclose(np.exp(z[:, 32:44] * 10).sum(1), 1.0, atol=1.0e-5)
        self.assertTrue(((z[:, 44:] >= 0.0) & (z[:, 44:] <= 1.0)).all())

    def test_windows_and_choice_boundaries(self):
        a = self.apply([gs.Gesture(1, 0, start=0.35, end=0.6)])
        b = self.apply([gs.Gesture(1, 1, start=0.35, end=0.6)])
        self.assertTrue(np.any(a != b))
        self.assertFalse((a != b)[:136].any() or (a != b)[159:].any())
        c = self.apply([gs.Gesture(1, 0, start=0.35, end=0.6), gs.Gesture(1, 1, start=0.6)])
        np.testing.assert_array_equal(a[:160], c[:160])
        with self.assertRaises(ValueError):
            self.apply([gs.Gesture(1, 0), gs.Gesture(1, 1, start=0.5)])

    def test_invalid_input_is_never_silently_accepted(self):
        for args in [(0, -1), (0, 1, 1.01), (0, 0, 0.5, 0.4, 0.4), (1, 0, np.nan)]:
            with self.assertRaises(ValueError):
                gs.Gesture(*args)
        for g in (gs.Gesture(0, 3), gs.Gesture(3, 0), gs.Gesture(4, 0), gs.Gesture(0, 0, end=0.01)):
            with self.assertRaises(ValueError):
                self.apply([g])
        with self.assertRaises(ValueError):
            gs.by_key(self.keys, 70, 65, 1)
        self.model.train()
        with self.assertRaises(ValueError):
            self.apply([])

    def test_gradients_reach_only_selected_heads(self):
        x = torch.tensor(self.x[:4], requires_grad=True)
        out = self.model(
            x, torch.tensor([0, 1, 2, 3]), torch.tensor(self.keys), torch.ones(4, dtype=torch.long)
        )
        out.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(self.model.offset.grad[1].abs().sum(), 0.0)
        self.assertFalse(self.model.offset.grad[0].any())


if __name__ == "__main__":
    unittest.main()
