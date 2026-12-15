import unittest

import numpy as np

from experiments.check_pitch import track, measure
from utvocal.dsp import SR


class PitchMeterTests(unittest.TestCase):
    def test_known_shifts_and_silence(self):
        t = np.arange(SR)/SR
        base = track(np.sin(2*np.pi*330*t))
        for cents in (-200, 200):
            hz = 330*2**(cents/1200)
            edited = track(np.sin(2*np.pi*hz*t))
            score = measure(base, edited, np.ones(len(base), dtype=bool), cents)
            self.assertEqual(score["within_50"], len(base))
            self.assertAlmostEqual(score["median_cents"], cents, delta=.1)
        silence = track(np.zeros_like(t))
        self.assertTrue(np.isnan(silence).all())
        self.assertIsNone(measure(base, silence, np.isfinite(base), 200)["median_cents"])
