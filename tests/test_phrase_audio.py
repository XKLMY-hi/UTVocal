from types import SimpleNamespace
import unittest

import numpy as np

from experiments import phrase_audio as pa
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR, HOP


class PhraseAudioTests(unittest.TestCase):
    def test_partition_at_rests_preserves_frames_and_lead(self):
        spans = np.array([[-259,1440],[2870,3350],[8800,9990]])
        ranges = pa.ranges(spans,259,48,maximum=20)
        self.assertEqual(ranges,[(0,16),(36,44)])
        for a,b in spans+259:
            self.assertEqual(sum(i*HOP <= a and b <= j*HOP for i,j in ranges),1)
        with self.assertRaises(ValueError):
            pa.ranges(spans,258,48)
        with self.assertRaises(ValueError):
            pa.ranges(np.array([[0,45000]]),0,200,maximum=100)
        with self.assertRaises(ValueError):
            pa.ranges(np.array([[0,4500],[3981,10000]]),0,50)

    def test_sparse_native_measurement_matches_dense_analysis(self):
        x = np.random.default_rng(497).standard_normal(HOP*196).astype(np.float32)*.1
        windows = [(0,0,14),(4,93,101),(3,185,196)]
        indices, local = pa.indices(windows,196)
        true = ac.analyze(x,version=ac.REFINED)
        subset = pa.analyze(x, indices)
        # ONSET is a finite difference on the full timeline. The scorer uses only
        # level, periodicity and envelope shape from the selected frames.
        fields = np.r_[ac.LEVEL,ac.STRENGTH,ac.ENV.start:ac.ENV.stop]
        np.testing.assert_allclose(subset[:,fields],true[indices][:,fields], atol=1.e-6)
        np.testing.assert_allclose(pa.motion(subset,local),pa.motion(true,windows),atol=1.e-6)
        with self.assertRaises(ValueError):
            pa.indices([(0,24,30)],24)

    def test_intervals_outside_notes_stay_in_denominator(self):
        x = np.sin(2*np.pi*np.arange(SR)*440/SR).astype("f")
        plan = SimpleNamespace(lead=2*HOP, samples=SR, pitch=np.zeros(202))
        pred = SimpleNamespace(plan=plan,spans=np.array([[0,SR//2]]))
        got = pa.evidence(x,[(1,12,28),(1,140,160)],pred)
        self.assertEqual(got,dict(total=2,written=1,detected=2,correct=1,octave=0))
        padded = pa.align(np.r_[np.ones(plan.lead),x],pred,208)
        self.assertEqual(len(padded),208*HOP)
        np.testing.assert_array_equal(padded[:len(x)],x)
        self.assertFalse(padded[len(x):].any())
        with self.assertRaises(ValueError):
            pa.align(x,pred,208)
