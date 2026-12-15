import unittest
import numpy as np

from experiments import channel_audit as audit
from utvocal import analysis_v2 as ac


class ChannelTests(unittest.TestCase):
    def setUp(self):
        grid = np.arange(32)
        self.data = {}
        for name, y, offset in [("s1", np.sin(grid), 10.), ("s2", np.cos(grid), -10.)]:
            for i in (0, 1):
                key = (name, "neutral", "i", "3G", str(i))
                ref = audit.Snapshot(offset+i, True, y)
                self.data[key] = {microphone:ref for microphone in audit.DEVICES}

    def test_whole_productions_left_out_and_reference_mic_fixed(self):
        self.assertEqual(len(list(audit.challenges(self.data, 0))), 4)
        self.assertEqual(list(audit.challenges(self.data, 0, tight=True)), [])
        self.assertEqual(list(audit.challenges(self.data, 1)), [])
        for q, same, other in audit.challenges(self.data, 0):
            self.assertNotIn(q, [same, other])
            self.assertEqual(q[:4], same[:4])
            self.assertNotEqual(q[0], other[0])
        mic = audit.DEVICES[2]
        one = next(iter(self.data.values()))
        one[mic] = audit.Snapshot(0., False, np.zeros(32))
        result = audit.probes(self.data, 0)[mic]
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["stable"], 3)
        self.assertEqual(result["within"]["absolute"]["wins"], 4)
        self.assertEqual(result["across"]["absolute"]["wins"], 3)
        self.assertEqual(result["within"]["absolute"]["stable_wins"], 3)
        self.assertEqual(result["across"]["local"]["different"]["count"], 3)

    def test_device_disagreement_and_pitch_tolerance(self):
        mic = audit.DEVICES[1]
        one = next(iter(self.data.values()))
        orig = one[audit.BASE]
        one[mic] = audit.Snapshot(orig.pitch+1200., True, orig.shape+1)
        counts = audit.pairing(self.data, mic)
        self.assertEqual((counts["both_stable"], counts["octave"], counts["within_50"]), (4, 1, 3))
        self.assertAlmostEqual(counts["envelope_db"]["mean"], .25)
        self.assertEqual(counts["concordant_db"]["count"], 3)
        self.assertEqual(audit.octave_pairs(self.data, mic), {"higher":1, "neither":1})
        self.assertEqual(audit.nominal("4A"), 0)
        self.assertEqual(audit.nominal("3A#"), -1100)
        one[audit.BASE] = one[mic]
        self.assertEqual(len(list(audit.challenges(self.data, 0))), 2)

    def test_fixed_methods_and_window_shape(self):
        f = np.log2(np.array(ac.KNOTS))
        slope = (f-f.mean())*3
        x = audit.transform(slope)
        np.testing.assert_allclose(x[1], 0., atol=1.e-12)
        p = audit.windows(np.sin(np.arange(44100)*.01).astype(np.float32), 44100)
        self.assertEqual(p.shape, (16, ac.WINDOW))
        with self.assertRaises(ValueError):
            audit.windows(np.ones(120), 44100)
