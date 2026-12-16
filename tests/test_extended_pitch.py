import unittest

import numpy as np

from experiments import extended_pitch as meter


class PitchRange(unittest.TestCase):
    def test_wide_range_handles_lag_boundaries(self):
        hz = np.array([52.,67.,72.,98.,123.,220.,380.,565.,771.,1180.,1230.,1450.,1560.,1670.])
        t = 2*np.pi*np.arange(meter.SIZE)/meter.SR
        angle = hz[:,None]*t[None]
        x = np.sin(angle)+.7*np.sin(2*angle)+.15*np.cos(3*angle)
        y = meter.analyze(x)
        self.assertLess(abs(1200*np.log2(y[1:]/hz)).max(),2.)
        result = meter.compare(y,hz)
        self.assertEqual(result["total"]["hit"],[7,14,14])
        self.assertEqual(result["total"]["new"],7)
        self.assertEqual(result["above"]["octave"],[4,0,0])
        self.assertEqual(result["below"]["available"],[0,3,3])
        self.assertEqual(result["inside"]["lost"],0)

    def test_failure_and_regression_in_denominator(self):
        x = np.zeros((3,meter.SIZE))
        readings = meter.analyze(x)
        self.assertTrue(np.isnan(readings).all())
        readings[0,0]=440.
        readings[1:,1]=440.
        readings[1:,2]=[440.,455.]
        report = meter.compare(readings,np.full(3,440.))["total"]
        self.assertEqual(report["n"],3)
        self.assertEqual(report["new"],1)
        self.assertEqual(report["lost"],1)
        self.assertEqual(report["available"],[1,2,2])

    def test_chunked_batch_and_corrupt_input(self):
        x = np.tile(np.sin(2*np.pi*440.*np.arange(meter.SIZE)/meter.SR),(130,1))
        y = meter.analyze(x)
        self.assertEqual(y.shape,(3,130))
        np.testing.assert_allclose(y,440.,atol=.1)
        with self.assertRaises(ValueError):
            meter.analyze(x[:,:-1])
        with self.assertRaises(ValueError):
            meter.compare(y,np.zeros(130))
        x[0,0]=np.nan
        with self.assertRaises(ValueError):
            meter.analyze(x)
