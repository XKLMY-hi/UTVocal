import unittest

import numpy as np
import torch

from utvocal.gen2 import performer
from utvocal.gen2.hold_selection import allocate


class HoldSelection(unittest.TestCase):
    def test_score_budget_with_small_phrases(self):
        d = np.array([0.65, 0.649, 1, 1, 1], dtype=np.float32)
        p = [1, 5, 0, 1, 1]
        np.testing.assert_array_equal(allocate(d, p, 0.5), [-1, 0, 0, -1, 0])
        np.testing.assert_array_equal(allocate(d, p, 0), [0] * 5)
        np.testing.assert_array_equal(allocate(d, p, 1), [-1, 0, -1, -1, -1])
        np.testing.assert_array_equal(allocate(d, p, 1, minimum=2), [0] * 5)

    def test_pins_are_excluded_even_on_short_notes(self):
        pins = np.array([1, -1, 0, 1, -1, -1])
        d = [0.1, 1, 1, 1, 1, 1]
        p = [0, 1, 2, 0, 3, 1]
        np.testing.assert_array_equal(
            allocate(d, p, 0.5, choices=pins), [1, -1, 0, 1, -1, 0]
        )
        np.testing.assert_array_equal(
            allocate(d, p, 0, choices=pins), [1, 0, 0, 1, 0, 0]
        )
        np.testing.assert_array_equal(pins, [1, -1, 0, 1, -1, -1])

    def test_stable_priority_and_monotone_fraction(self):
        high = 2**64 - 1
        p = np.array([high - 1, high, high, 0], dtype="uint64")
        chosen = []
        for i in (1, 2, 3, 4):
            ids = np.flatnonzero(allocate([1] * 4, p, i / 4) == -1)
            self.assertTrue(set(chosen).issubset(ids))
            self.assertEqual(set(ids), set([1, 2, 0, 3][:i]))
            chosen = ids

    def test_planner_uses_automatic_lead_in_and_honors_manual_choice(self):
        time = performer.SR
        events = [[i * time, (i + 1) * time, 60, 0] for i in range(4)]
        grid = performer.clock(events, 4 * time)
        net = performer.Planner(width=8).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        choices = allocate(grid.duration, [0, 4, 2, 1], 0.5, choices=[1, 0, -1, -1])
        pred = performer.perform(net, grid, vibrato=choices, preference=1, density=None)
        for note in (1, 3):
            self.assertFalse(pred.depth[grid.index == note].any())
        automatic = pred.depth[grid.index == 2]
        self.assertEqual(float(automatic[0]), 0.0)
        self.assertGreater(float(automatic.max()), 0.0)
        manual = performer.perform(net, grid, vibrato=[1, 0, 0, 0], density=0)
        np.testing.assert_array_equal(
            pred.depth[grid.index == 0], manual.depth[grid.index == 0]
        )

    def test_reject_bad_inputs(self):
        for d, p, f, kw in (
            ([], [], 0.5, {}),
            ([1], [1, 2], 0.5, {}),
            ([1], [np.nan], 0.5, {}),
            ([0], [1], 0.5, {}),
            ([np.inf], [1], 0.5, {}),
            ([1], [1], 1.1, {}),
            ([1], [1], True, {}),
            ([1], [1], 0.2, {"choices": [2]}),
            ([1], [1], 0.2, {"choices": [False]}),
            ([1], [1], 0.2, {"minimum": -1}),
        ):
            with self.assertRaises(ValueError):
                allocate(d, p, f, **kw)
