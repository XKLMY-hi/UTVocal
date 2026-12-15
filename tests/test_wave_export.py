import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf

from utvocal.__main__ import export_wave,peak_dbfs
from utvocal.dsp import SR


class WaveExportTests(unittest.TestCase):
    def test_floating_peak_and_global_gain(self):
        with TemporaryDirectory() as temp:
            x = np.array([0.,.1,1.4,-2.7,.8,-.3],dtype=np.float32)
            original = x.copy()
            for j,cap in enumerate((None,0.,-1.25,-24.,-120.)):
                path = Path(temp)/f"{j}.wav"
                gain = export_wave(path,x,cap)
                y,sr = sf.read(path,dtype="float32")
                self.assertEqual(sr,SR)
                self.assertEqual(sf.info(path).subtype,"FLOAT")
                if cap is None:
                    self.assertEqual(gain,1.)
                    np.testing.assert_array_equal(y,x)
                else:
                    self.assertLessEqual(float(abs(y).max()),10**(cap/20.))
                    self.assertAlmostEqual(float(abs(y).max())/10**(cap/20.),1.,places=6)
                    np.testing.assert_allclose(y,x.astype(float)*gain,rtol=1e-7)
                np.testing.assert_array_equal(x,original)
                with self.assertRaises(FileExistsError):
                    export_wave(path,x,cap)

    def test_never_amplify_or_accept_invalid_samples(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for j,x in enumerate((np.zeros(24),np.array([-.01,.02]))):
                path = root/f"{j}.wav"
                self.assertEqual(export_wave(path,x,-6.),1.)
                np.testing.assert_array_equal(sf.read(path,dtype="float32")[0],x.astype(np.float32))
            for bad in ([np.nan],[np.inf],[[-1.]],[]):
                with self.assertRaises(ValueError):
                    export_wave(root/"bad.wav",bad,-3.)
            self.assertFalse((root/"bad.wav").exists())
            for v in ("nan","inf",.25,-121):
                with self.assertRaises(argparse.ArgumentTypeError):
                    peak_dbfs(v)


if __name__=="__main__":
    unittest.main()
