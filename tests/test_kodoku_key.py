import unittest

import numpy as np

from experiments import kodoku_key as key


class KodokuKeyTests(unittest.TestCase):
    def test_early_notes_equal_weight_and_no_future_leak(self):
        ids = np.r_[0, 1, 2, 3, np.full(80, 4, int), np.arange(5, 20)]
        delta = np.select([ids < 4, ids == 4], [-1198., 3.], default=497.)
        core = np.ones(len(ids), dtype=bool)
        out = key.calibrate(20, ids, core, delta)
        self.assertEqual((out["cut"], out["available"], out["support"], out["shift"]), (5, 5, 4, -12))
        delta[ids >= 5] = 0.
        self.assertEqual(key.calibrate(20, ids, core, delta), out)
        self.assertEqual(key.calibrate(20, ids, core & (ids >= 2), delta)["shift"], 0)
        self.assertEqual(key.calibrate(20, ids, core, delta+48.)["shift"], 0)
        self.assertEqual(key.calibrate(20, ids, core & (ids >= 5), delta)["available"], 0)

    def test_independent_half_frequency_check_on_native_samples(self):
        t = np.arange(44100)/44100
        args = np.array([.1, .5, .9]), np.full(3, 150.), 44100
        upper = .2*np.sin(300*2*np.pi*t)
        lower = upper+.08*np.sin(150*2*np.pi*t)
        self.assertEqual(key.evidence(upper, *args)["clear"], 0)
        proof = key.evidence(lower, *args)
        self.assertEqual(proof["clear"], 3)
        self.assertGreater(proof["odd_db"], 15)
        with self.assertRaises(ValueError):
            key.evidence(lower[:20000], *args)
