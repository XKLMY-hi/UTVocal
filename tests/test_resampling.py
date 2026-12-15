import unittest

import numpy as np

from utvocal.dsp import SR
from utvocal.resampling import kernel, to_48k


class ResamplingTests(unittest.TestCase):
    def response(self, rate, hz):
        raw = np.sin(np.arange(2*rate)*(2*np.pi*hz/rate)).astype(np.float32)
        y = to_48k(raw, rate)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(len(y), 2*SR)
        return abs(np.fft.rfft(y[SR//2:3*SR//2]))*2/SR

    def test_44k_import(self):
        a = self.response(44100, 20000)
        self.assertLess(abs(20*np.log10(a[20000])), .01)
        self.assertLess(a[22051:].max(), 1e-4)
        b = self.response(44100, 22000)
        self.assertLess(b[22051:].max(), 1e-4)
        self.assertFalse(kernel(160).flags.writeable)

    def test_96k_import_and_aliasing(self):
        self.assertGreater(self.response(96000, 22000)[22000], .999)
        self.assertLess(self.response(96000, 25000).max(), 1e-4)

    def test_length_and_impulse_alignment(self):
        for rate in (16000, 32000, 44100, 48000, 96000):
            x = np.zeros(rate+157, dtype=np.float32)
            x[rate//2] = .5
            y = to_48k(x, rate)
            self.assertEqual(len(y), (len(x)*SR+rate-1)//rate)
            self.assertEqual(np.argmax(abs(y)), SR//2)
            if rate == SR:
                np.testing.assert_array_equal(x, y)
        with self.assertRaises(ValueError):
            to_48k(x, 1)
