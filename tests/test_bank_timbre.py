import dataclasses
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import bank_transfer as study
from utvocal import analysis_v2 as ac, bank_timbre as bt, performance as perf, vowel_profile as vp
from utvocal.dsp import HOP, SR
from utvocal.timbre import centered


def synthetic():
    freqs = np.array(ac.KNOTS, dtype=float)
    centers = 400+180*np.arange(5)[:, None]
    return -.7+np.exp(-((freqs-centers)/340.)**2)*.7-.25*np.log1p(freqs/1900)


class BankTimbreTests(unittest.TestCase):
    def test_crossed_references_cannot_repeat_score_targets(self):
        from experiments import adaptive_profile as panel
        x = np.random.default_rng(282).normal(0., .1, (6, 48*HOP)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "overlap"):
            panel.extract({("ref", 0, 0, 0):x, ("query", 0, 0, 0):x.copy()})
        truth = {(k, 0, v):np.full(32, k+10*i) for i, v in enumerate(bt.VOWELS) for k in range(3)}
        case = panel.assess(dict(wave=(np.zeros(32), True, (7, 1))), truth, 0, 0, "a")
        x = case["wave"]
        self.assertTrue(x["vowel"] and x["style"] and x["active"])
        self.assertEqual(x["mae_db"], 0.)
        self.assertEqual((x["pitch_hits"], x["octaves"]), (7, 1))
        report = panel.summarize([dict(source=i, target=0, style=0, systems={"arm":case}) for i in [0, 6]])
        self.assertEqual(report["different"]["n"], 1)
        self.assertEqual(report["octave_or_more"]["n"], 1)
        self.assertEqual(report["all"]["systems"]["arm"]["wave"]["pitch_hits"], 14)
        self.assertFalse(panel.nearest(0., [0., 0.], 0, True))
        self.assertFalse(panel.nearest(0., [0., 1.], 0, False))

    def test_adaptive_calibration_only_uses_support_and_is_order_independent(self):
        from utvocal.singer_prior import SingerPrior, NOTES, MODES
        mean = np.zeros((len(NOTES), 5, 32))
        gains = np.zeros((2, 5, 2))
        gains[0, :, 0] = .6
        prior = SingerPrior(mean, np.stack([mean]*len(MODES)), gains)
        base = synthetic()[:4]
        def create(observed):
            return [bt.Reference(v, 60., y, str(i)*64, 0, 16, 1., 0.)
                    for i, (v, y) in enumerate(zip("aiue", observed, strict=True))]
        refs = create(vp.warp(base, 1.4))
        choice, errors = vp.choose_method(refs, base, prior)
        self.assertEqual(choice, "warp")
        self.assertEqual(len(errors["warp"]), 4)
        choice2, errors2 = vp.choose_method(refs[::-1], base[::-1], prior)
        self.assertEqual(choice2, choice)
        np.testing.assert_allclose(errors["warp"], errors2["warp"][::-1])
        models = ("a"*64, "b"*64)
        p = vp.Profile.from_pairs(models, refs, base, method="adaptive", prior=prior)
        q = vp.Profile.from_pairs(models, refs, base)
        np.testing.assert_array_equal(p.shifts, q.shifts)
        self.assertEqual(p.stretch, q.stretch)
        self.assertEqual(vp.choose_method(refs[:2], base[:2], prior), ("scalar", {}))
        flat = np.zeros_like(base)
        self.assertEqual(vp.choose_method(create(flat), flat, prior)[0], "scalar")
        for bad_refs, bad_base in ((refs*2, base), (refs, base[:2]), (refs, base*np.nan),
                                   ([refs[0]]*4, base)):
            with self.assertRaises(ValueError):
                vp.choose_method(bad_refs, bad_base, prior)
        with self.assertRaises(ValueError):
            vp.Profile.from_pairs(models, refs, base, method="adaptive")

    def test_scalar_profile_shrinks_missing_and_present_vowels_separately(self):
        from utvocal.singer_prior import SingerPrior, NOTES, MODES
        base = np.zeros((len(NOTES), 5, 32))
        gains = np.zeros((2, 5, 2))
        gains[0, 1] = [.5, 0.]
        gains[1, 1] = [.2, .4]
        prior = SingerPrior(base, np.stack([base]*len(MODES)), gains)
        x = synthetic()[:2]
        d = centered(x)*.3
        refs = [bt.Reference(v, 60., y, str(i)*64, 0, 16, 1., 0.)
                for i, (v, y) in enumerate(zip("ae", x+d))]
        models = ("a"*64, "b"*64)
        p = vp.Profile.from_pairs(models, refs, x, method="scalar", prior=prior)
        avg = d.mean(0)
        np.testing.assert_allclose(p.shifts[0], avg*.2+d[0]*.4, atol=1.e-8)
        np.testing.assert_allclose(p.shifts[3], avg*.2+d[1]*.4, atol=1.e-8)
        np.testing.assert_allclose(p.shifts[4], avg*.5, atol=1.e-8)
        self.assertEqual((p.stretch, p.contrast), (1., 1.))
        with self.assertRaises(ValueError):
            vp.Profile.from_pairs(models, refs, x, method="scalar")
        with self.assertRaises(ValueError):
            vp.Profile.from_pairs(models, refs, x, prior=prior)

    def test_window_after_landmark_and_exact_limits(self):
        p = np.zeros((50, ac.CHANNELS))
        p[:, ac.LEVEL] = -.5
        p[:, ac.STRENGTH] = 1.
        p[:, ac.PITCH] = -700.
        self.assertEqual(bt.stable(p, 16*HOP), 20)
        p[34, ac.STRENGTH] = .3
        self.assertIsNone(bt.stable(p, 16*HOP))
        p[34, ac.STRENGTH] = .9
        p[34, ac.PITCH] = -595.
        self.assertIsNone(bt.stable(p, 16*HOP))
        p[34, ac.PITCH] = -600.
        self.assertEqual(bt.stable(p, 16*HOP), 20)
        with self.assertRaises(ValueError):
            bt.stable(p, -1)

    def test_analysis_rejects_silence_and_unstable_signal(self):
        samples = np.arange(SR//2+9)
        x = .1*np.sin(2*np.pi*440*samples/SR)
        ref = bt.measure(x, 0, "a", "dummy")
        self.assertAlmostEqual(ref.midi, 69., delta=.1)
        self.assertGreaterEqual(ref.frames, 16)
        self.assertIsNone(bt.measure(np.zeros_like(x), 0, "a", "silence"))
        self.assertIsNone(bt.measure(x[:12*HOP], 0, "a", "short"))
        self.assertIsNone(bt.measure(x, len(x), "a", "after_end"))
        with self.assertRaises(ValueError):
            bt.measure(x, 0, "N", "nasal")

    def test_profile_calibration_has_no_query_argument(self):
        x = synthetic()
        target = vp.warp(x, 1.34)*1.14
        scale, gain, bias = vp.estimate(target[1:], x[1:])
        self.assertAlmostEqual(scale, 1.34, delta=.04)
        self.assertAlmostEqual(gain, 1.14, delta=.04)
        self.assertLess(abs(bias).mean(), .015)
        np.testing.assert_allclose(vp.warp(x, 1.), centered(x), atol=1.e-12)
        scaled, gained, other = vp.estimate(target[1:]+.7, x[1:]-.1)
        self.assertEqual(scale, scaled)
        self.assertAlmostEqual(gain, gained)
        np.testing.assert_allclose(other, bias, atol=1.e-12)
        for invalid in (x[0], x[:0], np.tile(x, (2, 1))):
            with self.assertRaises(ValueError):
                vp.estimate(invalid, invalid)
        with self.assertRaises(ValueError):
            vp.warp(x, 0.)

    def test_masked_inference_changes_only_active_envelope(self):
        x = synthetic()
        refs = tuple(bt.Reference(v, 60., y, str(i)*64, 1, 16, .98, 30.)
                     for i, (y, v) in enumerate(zip(vp.warp(x[1:], 1.32), "iueo")))
        voice = SimpleNamespace(models=("a"*64, "b"*64))
        a = vp.Profile.from_pairs(voice.models, refs, x[1:])
        self.assertFalse("a" in dict(a.sources))
        np.testing.assert_array_equal(a.shifts[0], a.shifts[5])
        with self.assertRaises(ValueError):
            vp.Profile.fit(voice, [refs[0], refs[0]])
        plan = SimpleNamespace(on=np.arange(25)>2, consonant=np.zeros(25, bool),
                               vowels=np.zeros(25, int))
        p = np.zeros((25, ac.CHANNELS), dtype=np.float32)
        p[:, ac.ACTIVE] = plan.on
        p[:, ac.PITCH] = -1200.
        p[:, ac.ENV] = x[0]-max(x[0])
        before = p.copy()
        pred = perf.Prediction(None, plan, p, np.empty((0, 2)), np.empty(0))
        out = a.apply(voice, pred).controls
        np.testing.assert_array_equal(before, p)
        np.testing.assert_array_equal(before[~plan.on], out[~plan.on])
        self.assertTrue((out[:, ac.ENV] != before[:, ac.ENV]).any())
        np.testing.assert_array_equal(out[:, :ac.ENV.start], before[:, :ac.ENV.start])
        np.testing.assert_array_equal(out[:, ac.ENV.stop:], before[:, ac.ENV.stop:])
        with self.assertRaises(ValueError):
            a.apply(SimpleNamespace(models=("c"*64, "b"*64)), pred)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"profile.json"
            a.save(path)
            with self.assertRaises(FileExistsError):
                a.save(path)
            loaded = vp.Profile.load(path)
            np.testing.assert_array_equal(loaded.apply(voice, pred).controls, out)
        with self.assertRaises(ValueError):
            dataclasses.replace(a, stretch=np.inf)
        with self.assertRaises(ValueError):
            dataclasses.replace(a, sources=a.sources+a.sources[:1])

    def test_unvoiced_or_ambiguous_predictions_count_as_misses(self):
        x = synthetic()
        candidates = [SimpleNamespace(envelope=z) for z in x]
        row = dict(shape=centered(x[2]), valid=True)
        self.assertTrue(study.nearest(row, candidates, 2))
        self.assertFalse(study.nearest(row, candidates, 1))
        self.assertFalse(study.nearest(dict(row, valid=False), candidates, 2))
        self.assertFalse(study.nearest(row, candidates+[candidates[2]], 2))
        self.assertFalse(study.nearest(row, candidates+[None], 2))
        cases = [dict(valid=False, iso=False, match=False, error_db=5., style=None, pitch=None),
                 dict(valid=True, iso=True, match=None, error_db=None, style=None, pitch=None)]
        summary = study.summarize(cases)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["match"], dict(correct=0, eligible=1))
        self.assertEqual(summary["errors"], 1)
