"""A demonstration may change pitch gestures without moving the score or adding an absolute offset."""

import unittest
from dataclasses import replace

import numpy as np
import torch

from utvocal.gen2 import diction, session
from utvocal.gen2 import inflection as inf
from utvocal.gen2 import performer as pc


class InflectionTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            self.expert = session.Expert(pc.Planner().eval(), diction.Diction().eval())
        self.notes = [
            diction.Syllable(4800, 24000, 60, "k", "a"),
            diction.Syllable(24000, 48000, 64, "s", "o"),
            diction.Syllable(55200, 76800, 62, "r", "a"),
            diction.Syllable(76800, 100800, 59, "m", "e"),
        ]
        self.samples = 110400
        self.base = self.expert.propose(self.notes, self.samples, density=0.0)
        self.events = np.array([(n.start, n.end, n.midi) for n in self.notes])
        self.at = ((np.arange(len(self.base.performance.pitch)) + 0.5) * pc.HOP).astype(
            int
        ) - self.base.lead
        self.t = self.at[self.base.performance.active]
        self.y = self.base.performance.center[self.base.performance.active].astype(float)

    def test_count_only_summary_and_pitch_invariance(self):
        t = self.t
        v = self.y.copy()
        v[(t < 4800 + 4200) | ((t >= 55200) & (t < 55200 + 4200))] -= 55.0
        v[((t <= 48000) & (t > 48000 - 4200)) | (t > 100800 - 4200)] -= 35.0
        _, a = self.expert.observe(self.notes, self.samples, t, v)
        _, b = self.expert.observe(self.notes, self.samples, t, v + 31.0)
        self.assertEqual(a.count, (2, 2, 2, 2))
        self.assertEqual(a.suggest(), inf.Shape())
        np.testing.assert_allclose(a.total, b.total, atol=1.0e-6)
        shape = (a + b).suggest()
        self.assertLess(shape.attack, -20.0)
        self.assertLess(shape.release, -10.0)
        self.assertAlmostEqual(shape.speed, 0.0)
        self.assertAlmostEqual(shape.anticipation, 0.0)
        _, c = self.expert.observe(self.notes, self.samples, t, v + 1200.0)
        self.assertEqual(c, inf.Statistics())

    def test_independent_relative_transition(self):
        shifted = self.y.copy()
        for i, sign in [(24000, 1), (76800, -1)]:
            shifted[(self.t >= i - 4100) & (self.t < i)] += sign * 65.0
            shifted[(self.t >= i) & (self.t < i + 4100)] += sign * 10.0
        _, z = self.expert.observe(self.notes, self.samples, self.t, shifted)
        shape = (z + z + z).suggest()
        self.assertLess(shape.speed, 0.0)
        self.assertGreater(shape.anticipation, 0.0)
        self.assertAlmostEqual(shape.attack, 0.0)
        self.assertAlmostEqual(shape.release, 0.0)

    def test_integrated_planner_preserves_controls_and_silence(self):
        shape = inf.Shape(-80.0, -40.0, -0.2, 0.1)
        z = self.expert.propose(self.notes, self.samples, density=0.0, shape=shape)
        a, b = self.base.performance, z.performance
        self.assertEqual(z.score_id, self.base.score_id)
        np.testing.assert_array_equal(z.marks, self.base.marks)
        for key in ("active", "db", "rate", "depth", "probability"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        np.testing.assert_array_equal(a.pitch[~a.active], b.pitch[~a.active])
        self.assertGreater(abs(a.pitch - b.pitch).max(), 50.0)
        self.assertLess(abs(np.diff(b.pitch)[b.active[:-1] & b.active[1:]]).max(), 100.0)
        lock = np.zeros(len(a.pitch), bool)
        lock[np.flatnonzero(a.active)[:4]] = True
        proposal = z.edited(np.full(len(a.pitch), 157.0), lock)
        np.testing.assert_array_equal(proposal.performance.pitch[lock], 157.0)

    def test_transposition_and_bypass(self):
        shape = inf.Shape(30.0, -55.0, 0.2, 0.06)

        def calculate(n, s):
            return self.expert.propose(n, self.samples, density=0.0, shape=s).performance.pitch

        np.testing.assert_array_equal(
            self.base.performance.pitch, calculate(self.notes, inf.Shape())
        )
        trial = calculate(self.notes, shape)
        moved = calculate([replace(n, midi=n.midi + 7) for n in self.notes], shape)
        np.testing.assert_allclose(moved, trial + 700.0, atol=0.0003)

    def test_invalid_examples_or_overrides(self):
        blank = inf.observe(self.events, np.array([], int), [], self.base.performance.center)
        self.assertEqual(blank, inf.Statistics())
        for arg in [
            {"attack": float("nan")},
            {"speed": 1.0},
            {"release": -175.0},
            {"anticipation": 0.401},
        ]:
            with self.assertRaises(ValueError):
                inf.Shape(**arg)
        with self.assertRaises(ValueError):
            inf.Statistics((0, 0, -1, 0))
        with self.assertRaises(ValueError):
            inf.Statistics(total=(0.0, 2.0, 0.0, 0.0))
        for bad in [self.events[::-1], self.events[:, :2], self.events.astype(float)]:
            with self.assertRaises(ValueError):
                inf.observe(bad, self.t, self.y, self.base.performance.center)
        with self.assertRaises(ValueError):
            self.expert.observe(self.notes, self.samples, self.t[::-1], self.y)
