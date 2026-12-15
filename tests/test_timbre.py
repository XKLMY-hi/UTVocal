import unittest

import numpy as np

from experiments import missing_vowel, timbre_match, timbre_panel
from utvocal import analysis_v2 as ac, timbre


class TimbreTests(unittest.TestCase):
    def test_windows_have_unique_frame_votes(self):
        n = 60
        p = np.zeros((n,ac.CHANNELS),np.float32)
        p[:,ac.STRENGTH] = 1.
        p[:,ac.ENV] = np.linspace(-.05,-.45,n)[:,None]
        r = list(timbre_panel.summaries(p))
        self.assertEqual(len(r), 1)
        self.assertEqual((r[0]["frames"],r[0]["anchor"]),(n,69))
        self.assertAlmostEqual(r[0]["envelope"][0], -.25, places=6)
        p[:16,ac.STRENGTH] = 0.
        self.assertEqual(list(timbre_panel.summaries(p))[0]["frames"], n-16)
        p[:,ac.PITCH] = np.arange(n)*30
        self.assertFalse(list(timbre_panel.summaries(p)))

    def test_gallery_and_calibration_are_separate(self):
        x = np.random.default_rng(353).normal(size=(2,7,4,5,32))
        f = timbre_match.features(x,x[...,:1],[0,1,2,3],[4,5,6])
        with self.assertRaises(ValueError):
            timbre_match.features(x,x[...,:1],[0,1,2,3],[3,4,5])
        with self.assertRaises(ValueError):
            timbre_match.features(x,x[...,:1],[1,2,3,4],[0,5,6])
        x[1] = np.nan  # No query recording may influence any reference template.
        g = timbre_match.features(x,x[...,:1],[0,1,2,3],[4,5,6])
        for key in f:
            np.testing.assert_array_equal(f[key][0],g[key][0])

    def test_cross_pitch_trial_axes_and_ties(self):
        identity = np.broadcast_to(np.eye(4)[None,:,None,None,:], (2,4,3,5,4))
        for mode,hits,ties in timbre_match.trial(identity):
            self.assertTrue(hits.all(), mode)
            self.assertFalse(ties.any())
            self.assertEqual(hits.shape[:3], (3,3,4))
        for _,hits,ties in timbre_match.trial(np.ones_like(identity)):
            self.assertFalse(hits.any())
            self.assertTrue(ties.all())

    def test_no_hidden_vowel_or_other_pitch_in_prediction(self):
        rng = np.random.default_rng(846)
        x = rng.normal(size=(7,3,5,32))*.1
        _,before = missing_vowel.predict(x[:4],x[4:])
        changed = x.copy()
        changed[0,:,1,:] = 20*rng.normal(size=(3,32))
        changed[0,1:] = 10.
        _,after = missing_vowel.predict(changed[:4],changed[4:])
        for key in before:
            np.testing.assert_array_equal(before[key][0,0,:,1],after[key][0,0,:,1])
            self.assertLessEqual(before[key].max(),0.)
            self.assertGreaterEqual(before[key].min(),-ac.LOG_SPAN/5)
        with self.assertRaises(ValueError):
            timbre.identity(np.zeros((0,32)),np.zeros((0,32)))
        with self.assertRaises(ValueError):
            timbre.transfer(x[0],x[1],1.2)

    def test_linear_transfer_oracle(self):
        rng = np.random.default_rng(47)
        x = rng.normal(size=(1,4,5,32))*.1+rng.normal(size=(7,1,1,32))*.1
        coef,pred = missing_vowel.predict(x[:4],x[4:])
        self.assertAlmostEqual(coef,1.,places=6)
        scores = missing_vowel.scores(pred["fitted"],x[:4])
        self.assertLess(scores["db"].max(),1e-7)
        self.assertTrue(scores["voice"].all())
        self.assertTrue(scores["vowel"].all())
        wrong = missing_vowel.scores(pred["fitted"][[1,2,3,0]],x[:4])
        self.assertFalse(wrong["voice"].any())
        replaced = missing_vowel.scores(np.roll(pred["fitted"],1,axis=3),x[:4])
        self.assertFalse(replaced["vowel"].any())
