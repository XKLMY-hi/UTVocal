"""Synthetic score checks. No external assets are needed."""

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from utvocal.gen2 import diction as dc
from utvocal.gen2 import events as ev
from utvocal.gen2 import performer as pc


class TestPerformance(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.model = pc.Planner(24).eval()
        self.events = [
            (1200, 30000, 60, 1),
            (30000, 67200, 67, 0),
            (75000, 136800, 62, 3),
            (136800, 172800, 65, 2),
        ]
        self.g = pc.clock(self.events, 176001, 361)

    def test_phrase_context_and_silence(self):
        g = self.g
        self.assertEqual(len(g.active), (176001 + 361 + 239) // 240)
        self.assertEqual(g.neighbors.tolist(), [[0, 0, 1], [0, 1, 1], [2, 2, 3], [2, 3, 3]])
        before = pc.perform(self.model, g, preference=1.0)
        other = self.events[:2] + [(75000, 91000, 95, 0)]
        after = pc.perform(self.model, pc.clock(other, 176001, 361), preference=1.0)
        np.testing.assert_allclose(before.pitch[g.index < 2], after.pitch[g.index < 2], atol=0.001)
        self.assertFalse(before.depth[~g.active].any())
        self.assertFalse(before.db[~g.active].any())
        np.testing.assert_array_equal(before.center[~g.active], before.pitch[~g.active])

    def test_transpose_and_dynamics(self):
        rows = [(a, b, m + 12, c) for a, b, m, c in self.events]
        up = pc.clock(rows, 176001, 361)
        np.testing.assert_array_equal(self.g.features, up.features)
        p = pc.perform(self.model, self.g, preference=1.0)
        q = pc.perform(self.model, up, preference=1.0)
        np.testing.assert_allclose(q.pitch - p.pitch, 1200.0, atol=0.001)
        for x, y in (
            (p.depth, q.depth),
            (p.db, q.db),
            (p.rate, q.rate),
            (p.probability, q.probability),
        ):
            np.testing.assert_array_equal(x, y)

    def test_explicit_vibrato_overrides_gate_and_budget(self):
        g = self.g
        z = pc.perform(self.model, g, preference=0.0, density=0.0, vibrato=[-1, 1, 0, 1])
        for i, flag in enumerate([False, True, False, True]):
            idx = (g.index == i) & g.active
            self.assertEqual(bool(z.depth[idx].any()), flag)
            self.assertLess(abs(float(np.mean(z.pitch[idx] - z.center[idx]))), 0.002)
        np.testing.assert_array_equal(pc.perform(self.model, g, amount=0.0).pitch, z.center)
        w = pc.perform(self.model, g, preference=1.0, density=0.5)
        self.assertEqual(sum(w.depth[g.index == i].any() for i in range(4)), 2)

    def test_whole_score_density_and_pins(self):
        phrase = np.ones(8, bool)
        dur = np.ones(8)
        confidence = np.linspace(0.6, 0.95, 8)

        def choose(**kwargs):
            return pc.select_holds(confidence, dur, phrase, **kwargs)

        self.assertEqual(choose(density=0.5).sum(), 8)
        last = np.zeros(8, bool)
        for k in range(9):
            current = choose(density=k / 8, scope="score")
            self.assertEqual(current.sum(), k)
            self.assertTrue(np.all(current >= last))
            np.testing.assert_array_equal(current, np.arange(8) >= 8 - k)
            last = current
        protected = [1] + [-1] * 6 + [0]
        result = choose(density=0.5, scope="score", vibrato=protected)
        np.testing.assert_array_equal(result, [1, 0, 0, 0, 1, 1, 1, 0])
        phrase[0] = False
        with self.assertRaises(ValueError):
            choose()

    def test_score_distribution_short_notes_and_ties(self):
        p = [0.6, 0.9, 0.7, 0.8, 0.99, 1.0]
        d = [1.0, 1.0, 1.0, 1.0, 0.1, 0.2]
        first = np.array([1, 0, 1, 0, 0, 0], bool)
        result = pc.select_holds(p, d, first, density=0.5, scope="score")
        np.testing.assert_array_equal(result, [0, 1, 0, 1, 0, 0])
        tied = pc.select_holds(np.ones(6), d, first, density=0.5, scope="score")
        np.testing.assert_array_equal(tied, [1, 0, 1, 0, 0, 0])
        for bad in [dict(scope="unknown"), dict(preference=-1), dict(density=np.nan)]:
            with self.assertRaises(ValueError):
                pc.select_holds(p, d, first, **bad)

    def test_late_vibrato_and_locked_frames(self):
        g = self.g
        p = pc.perform(self.model, g, vibrato=[1] * 4, windows=[(0.5, 1.0)] * 4)
        early = g.age < g.duration[g.index] * 0.5
        self.assertFalse(p.depth[early].any())
        self.assertTrue(p.depth[~early].any())
        mask = (g.index == 1) & g.active
        original = p.pitch.copy()
        replaced = p.edit(np.full(len(mask), -300.0), mask)
        self.assertTrue((replaced[mask] == -300.0).all())
        np.testing.assert_array_equal(replaced[~mask], original[~mask])
        np.testing.assert_array_equal(p.pitch, original)
        for x in (np.ones_like(mask), mask.astype(float)):
            with self.assertRaises(ValueError):
                p.edit(p.pitch, x)
        with self.assertRaises(ValueError):
            pc.perform(self.model, g, windows=[(0.9, 0.3)] * 4)

    def test_bad_inputs(self):
        for seq in (
            [],
            [(2, 2, 40, 1)],
            [(-1, 22, 50, 0)],
            [(0, 22, 128, 0)],
            [(0, 22, 50, 5)],
            [(0, 201, 50, 0)],
            [(0, 55, 51, 0), (54, 150, 54, 1)],
        ):
            with self.assertRaises(ValueError):
                pc.clock(seq, 200)
        for kwargs in (
            dict(vibrato=[1]),
            dict(preference=np.nan),
            dict(amount=-1.0),
            dict(density=1.2),
            dict(cadence="unknown"),
        ):
            with self.assertRaises(ValueError):
                pc.perform(self.model, self.g, **kwargs)
        with self.assertRaises(ValueError):
            pc.perform(self.model.train(), self.g)

    def test_extreme_jump_protection(self):
        g = pc.clock(
            [(0, 2400, 5, 0), (2400, 4800, 120, 0), (6000, 8400, 0, 1), (8400, 10800, 127, 0)],
            12000,
        )
        p = pc.perform(self.model, g, preference=0.0)
        steps = np.abs(np.diff(p.pitch)[g.active[:-1] & g.active[1:]])
        self.assertLessEqual(steps.max(), 95.01)
        self.assertEqual(p.pitch[~g.active].size, 10)
        replacement = np.where(g.index % 2 == 0, 0.0, 900.0)
        edited = p.edit(replacement, g.active)
        np.testing.assert_array_equal(replacement[g.active], edited[g.active])

    def test_differentiable_controls(self):
        g = self.g
        act = self.model(torch.from_numpy(g.features))
        outputs = self.model.trajectories(
            act, *[torch.as_tensor(a) for a in (g.neighbors, g.duration, g.cents, g.index, g.age)]
        )
        sum(o.square().mean() for o in outputs).backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue((self.model.head.weight.grad.abs().sum(1) > 0).all())


class TestDiction(unittest.TestCase):
    def setUp(self):
        self.seq = [
            dc.Syllable(0, 12000, 62, "k", "a"),
            dc.Syllable(12000, 16500, 67, "", "i"),
            dc.Syllable(17000, 24000, 63, "r", "o"),
        ]

    def test_phonemes_and_boundaries(self):
        x = dc.inputs(self.seq)
        self.assertEqual(x.shape, (3, dc.DIM))
        self.assertFalse(x[1, -dc.PHONE_DIM :].any())
        self.assertFalse(x[2, -2 * dc.PHONE_DIM : -dc.PHONE_DIM].any())
        raw = [[-180.0, 0.0], [50.0, 90.0], [-120.0, -40.0]]
        marks = dc.project(self.seq, raw)
        self.assertLess(marks[0, 0], 0)
        self.assertEqual(marks[1, 0], marks[1, 1])
        self.assertGreaterEqual(marks[2, 0], 16500)
        self.assertTrue((marks[:-1, 1] < marks[1:, 0]).all())
        with self.assertRaises(ValueError):
            dc.project(self.seq[::-1], raw)
        with self.assertRaises(ValueError):
            dc.Syllable(0, 120, 62, "?", "a")

    def test_neural_diction(self):
        model = dc.Diction(16).eval()
        marks = dc.predict(model, self.seq)
        self.assertEqual(marks.shape, (3, 2))
        self.assertTrue(np.issubdtype(marks.dtype, np.integer))
        self.assertTrue((marks[:, 0] <= marks[:, 1]).all())
        self.assertTrue((marks[:, 1] < [12000, 16500, 24000]).all())
        self.assertEqual(marks[1, 0], marks[1, 1])
        self.assertLess(marks[0, 0], marks[0, 1])


class TestBreaths(unittest.TestCase):
    def setUp(self):
        self.spans = [(10, 50), (110, 200)]
        self.tail = ev.Breath(ev.Kind.TAIL, 50, 65, 0)
        self.inhale = ev.Breath(ev.Kind.INHALE, 80, 104, variant="short")

    def test_only_explicit_events(self):
        for events in ([], [self.tail], [self.inhale], [self.inhale, self.tail]):
            gen = Mock(side_effect=lambda q: np.ones(q.stop - q.start))
            lane = ev.render(220, self.spans, events, gen)
            self.assertEqual(gen.call_count, len(events))
            allowed = np.zeros(220)
            for q in events:
                allowed[q.start : q.stop] = 1.0
            np.testing.assert_array_equal(allowed, lane)
        gen = Mock()
        muted = ev.Breath(ev.Kind.INHALE, 66, 80, gain=0.0)
        self.assertFalse(ev.render(220, self.spans, [muted], gen).any())
        gen.assert_not_called()

    def test_all_conflicts_rejected_before_synthesis(self):
        for q in (
            [self.tail, self.tail],
            [self.inhale, ev.Breath(ev.Kind.INHALE, 70, 90)],
            [ev.Breath(ev.Kind.TAIL, 51, 65, 0)],
            [ev.Breath(ev.Kind.TAIL, 50, 60, 1)],
            [ev.Breath(ev.Kind.INHALE, 98, 111)],
            [ev.Breath(ev.Kind.INHALE, 201, 221)],
            [{"enabled": True}],
        ):
            gen = Mock()
            with self.assertRaises(ValueError):
                ev.render(220, self.spans, q, gen)
            gen.assert_not_called()
        with self.assertRaises(ValueError):
            ev.Breath(ev.Kind.INHALE, 80, 90, 0)
        with self.assertRaises(ValueError):
            ev.Breath(ev.Kind.TAIL, 80, 90)
        for malformed in (np.zeros(1), np.full(15, np.nan), np.zeros((15, 1))):
            with self.assertRaises(ValueError):
                ev.render(220, self.spans, [self.tail], lambda _: malformed)


if __name__ == "__main__":
    unittest.main()
