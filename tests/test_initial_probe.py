import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments import initial_probe as ip, initial_reference as ir, initial_score as score
from utvocal import analysis_v2 as ac, japanese
from utvocal.dsp import SR,HOP
from utvocal.joint.recordings import Phone


class InitialFeatures(unittest.TestCase):
    def test_all_eleven_rows_including_irregular_kana(self):
        self.assertEqual(tuple(score.jb.ROLES.values()),ip.KANA)
        self.assertEqual("".join(score.jb.ROLES),ip.ROWS)
        self.assertEqual(len(ip.CANONICAL),55)
        for i,row in enumerate(ip.KANA):
            for v,k in zip(ip.VOWELS,row,strict=True):
                c,nucleus = japanese.phones(k)
                self.assertEqual(nucleus,v)
                p = (Phone(c,0,HOP),Phone(v,HOP,2*HOP))
                self.assertEqual(list(ip.events(p)),[(HOP,i,v,1)])
        self.assertNotIn(("ty","i"),ip.CANONICAL)
        self.assertNotIn(("k","A"),ip.CANONICAL)
        with self.assertRaises(ValueError):
            list(ip.events((Phone("k",0,1000),Phone("a",1001,2000))))

    def test_no_direct_pitch_or_absolute_level_features(self):
        x = np.random.default_rng(1).normal(0,.4,(3,len(ip.OFFSETS),ac.CHANNELS))
        y = x.copy()
        y[...,ac.PITCH] += 1200.
        y[...,ac.ACTIVE] = 0.
        y[...,ac.ONSET] = 5.
        y[...,ac.LEVEL] += .23
        y[...,ac.BANDS] += .23
        np.testing.assert_allclose(ip.features(x),ip.features(y),atol=1.e-6)
        y[...,ac.ENV] *= -1
        self.assertFalse(np.allclose(ip.features(x),ip.features(y)))
        y[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            ip.features(y)

    def test_landmark_cut_and_context(self):
        x = np.arange(150*ac.CHANNELS).reshape(150,-1)
        out = ip.cut(x,[40*HOP,80*HOP])
        self.assertEqual(out.shape,(2,len(ip.OFFSETS),ac.CHANNELS))
        np.testing.assert_array_equal(out[1],x[80+ip.OFFSETS])
        for a in ([10],[149*HOP],[70.2*HOP]):
            with self.assertRaises(ValueError):
                ip.cut(x,a)
        rng = np.random.default_rng(19)
        wav = rng.standard_normal(SR).astype(np.float32)*.02
        z = ir.waveform(wav,0)
        self.assertEqual(z.shape,(len(ip.OFFSETS),ac.CHANNELS))
        np.testing.assert_array_equal(ir.waveform(np.pad(wav,(743,0)),743),z)
        with self.assertRaises(ValueError):
            ir.waveform(wav,SR-1)

    def test_balanced_accuracy_skips_absent_rows(self):
        report = ip.matrix([0,0,0,1],[0,0,0,0])
        self.assertEqual(report["balanced"],.5)
        self.assertEqual(report["correct"],3)
        self.assertEqual(report["classes"],2)
        with self.assertRaises(ValueError):
            ip.matrix([0],[-1])
        with self.assertRaises(ValueError):
            ip.matrix([],[])

    def test_scores_context_and_network(self):
        x = torch.zeros(3,len(ip.OFFSETS),46)
        net = ip.Net(46)
        with torch.no_grad():
            z = ip.scores(net,x)
        self.assertFalse(net.training)
        self.assertEqual(z.shape,(3,11))
        self.assertTrue(torch.isfinite(z).all())
        torch.testing.assert_close(z[0],z[2])

    def test_no_other_training_split(self):
        with self.assertRaises(ValueError):
            ip.load(None,("nit","pjs","acv001"),"train")
        with self.assertRaises(ValueError):
            ip.source([SimpleNamespace(singer="bank")])

    def test_equalization_is_independent_of_initial(self):
        class Prior:
            @staticmethod
            def predict(script,bank,*,plan):
                return np.zeros((len(plan.pitch),ac.CHANNELS),dtype=np.float32)
        actor = SimpleNamespace(prior=Prior(),anchor="none")
        result = score.fixed(actor,None,score.jb.request(64,"i"))
        self.assertEqual(len(result.spans),len(ip.ROWS))
        np.testing.assert_array_equal(result.nuclei-result.spans[:,0],16*HOP)
        np.testing.assert_array_equal(result.plan.pitch,-500.)
        self.assertEqual(len(np.unique(np.diff(result.spans,axis=1))),1)
