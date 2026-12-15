import unittest

import numpy as np

from experiments import pitch_reference as ref
from utvocal import analysis_v2 as ac


class PitchReferenceTests(unittest.TestCase):
    def test_nearest_clock_no_interpolation_through_breaks(self):
        p = np.zeros((4, ac.CHANNELS))
        p[:, ac.PITCH] = [-1200, 0, 1200, -1200]
        p[:, ac.ACTIVE] = [1, 0, 1, 1]
        p[:, ac.STRENGTH] = [.5, 0., .49, .8]
        times = np.array([0., .0049, .005, .009, .010, .0199])
        np.testing.assert_array_equal(ref.align(p, times), [220, 220, 0, 0, 880, 220])
        np.testing.assert_array_equal(ref.align(p, times, half=True), [220, 220, 0, 0, 0, 220])
        with self.assertRaises(ValueError):
            ref.align(p, np.array([-.001, .021]))

    def test_misses_octaves_and_false_positives(self):
        truth = np.array([0., 0., 220., 220., 220., 220.])
        samples = np.array([0., 220., 0., 440., 220., 210.])
        c, err = ref.compare(samples, truth)
        self.assertEqual(c, dict(total=6, voiced=4, true_voiced=3, false_voiced=1,
                                 correct=1, octave=1, other=1, unvoiced=1))
        self.assertTrue(np.isinf(err[:3]).all())
        metrics = ref.measures([c, c])
        self.assertEqual(metrics["pitch50"], .25)
        self.assertAlmostEqual(metrics["overall"], 1/3)
        self.assertEqual(metrics["precision"], .75)
        with self.assertRaises(ValueError):
            ref.compare(np.array([np.nan]), np.array([0.]))
        with self.assertRaises(ValueError):
            ref.measures([dict(c, other=0)])

    def test_paired_cluster_singers_not_tracks(self):
        f = np.array([220., 0.])
        good, _ = ref.compare(f, f)
        bad, _ = ref.compare(np.zeros(2), f)
        rows = [dict(singer="A", a=bad, b=good)]*3+[dict(singer="B", a=good, b=bad)]
        paired = ref.paired(rows, "a", "b")
        self.assertEqual(paired["pitch50"]["singers"], 2)
        self.assertEqual(paired["overall"]["delta"], 0.)
        self.assertEqual(paired["pitch50"]["interval"], [-1., 1.])
        self.assertEqual(paired, ref.paired(rows, "a", "b"))
