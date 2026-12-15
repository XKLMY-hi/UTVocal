import copy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.compare_numeric import compare, index_cases
from experiments.numeric_audit import PROFILE, REST, calibrate, classify, observe, pitch_stats, summarize
from experiments.audit_harmonics import envelope
from experiments.verify_extremes import difference_pitch, spectrum
from utvocal.dsp import SR


class NumericAuditTests(unittest.TestCase):
    def test_independent_meter_and_descriptor(self):
        t = np.arange(SR//5)/SR
        for f in (123.47, 155.56, 196., 246.94, 987.77):
            x = .3*np.sin(2*np.pi*f*t)+.5*np.cos(4*np.pi*f*t)
            errors = 1200*np.log2(difference_pitch(x)/f)
            self.assertLess(abs(errors).max(), 1.)
        self.assertTrue(np.isnan(difference_pitch(np.zeros_like(t))).all())
        e = envelope(x)
        n = e.shape[1]//4
        np.testing.assert_allclose(spectrum(x, 180), np.median(e[:, n:-n], axis=1), atol=1e-8)

    def test_calibration_including_high_register(self):
        result = calibrate(json.loads(PROFILE.read_text(encoding="utf8")))
        self.assertGreater(result["tones"], 80)
        self.assertLess(result["max_p95_abs_cents"], 1.)
        self.assertEqual(result["silence_detections"], 0)

    def test_dropout_and_octave_counts(self):
        result = pitch_stats(np.array([110., 220., 440., np.nan, 0.]), 220)
        self.assertEqual(result["frames"], 5)
        self.assertEqual(result["detected"], 3)
        self.assertEqual(result["within_50"], 1)
        self.assertEqual(result["octave_errors"], 2)
        self.assertEqual(result["p95_abs"], 1200)
        missing = pitch_stats(np.full(10, np.nan), 220)
        self.assertIsNone(missing["median_bias"])
        self.assertEqual(missing["within_50"], 0)

    def test_equal_case_and_equal_frame_means(self):
        checks = dict(peak=.4, length_error=0, rest_abs=0)
        good = pitch_stats(np.full(90, 440), 440)
        bad = pitch_stats(np.full(10, np.nan), 440)
        s = summarize([good | checks, bad | checks])
        self.assertEqual(s["micro"], .9)
        self.assertEqual(s["macro"], .5)
        self.assertEqual(s["missing"], 10)

    def test_tied_templates_do_not_count(self):
        refs = [[0., 1.], [1., 0.]]
        queries = [[1., 0.], [0., 1.], [.5, .5]]
        np.testing.assert_array_equal(classify(refs, queries), [1, 0, -1])

    def test_note_window_excludes_preutterance_and_rest(self):
        pre = SR//8
        note = .2*np.sin(2*np.pi*440*np.arange(SR//10)/SR)
        audio = np.r_[np.zeros(REST), np.full(pre, .18), note, np.zeros(REST)]
        unit = SimpleNamespace(note=SimpleNamespace(start=REST+pre))
        phrase = SimpleNamespace(units=[unit], pitch=np.zeros(1), lead=0)
        renderer = SimpleNamespace(render=lambda *_: audio)
        stats, window = observe(renderer, phrase, len(note), 69, 0)
        np.testing.assert_array_equal(window, note)
        self.assertEqual(stats["frames"], stats["within_50"])
        self.assertEqual(stats["rest_abs"], 0.)
        audio[-1] = .1
        self.assertEqual(observe(renderer, phrase, len(note), 69, 0)[0]["rest_abs"], .1)
        renderer.render = lambda *_: audio[:-1]
        with self.assertRaises(RuntimeError):
            observe(renderer, phrase, len(note), 69, 0)

    def test_paired_reports_require_identical_grid_and_inputs(self):
        profile = dict(layers_midi={"_G4":67}, vowels="あ", consonant_vowels="",
                       offsets_cents=[0, 100], length_ratios=[1])
        rows = [dict(alias="- あ_G4", cents=s, ratio=1, samples=2880, frames=2, length_error=0,
                     within_50=1, detected=2) for s in [0, 100]]
        report = dict(protocol=profile, sources=[dict(alias="- あ_G4", native=2880)],
                      cases=rows, device="cpu", numpy="a", torch="b", window="note_start_v1")
        other = copy.deepcopy(report)
        other["cases"].reverse()
        other["cases"][0]["within_50"] = 2
        result = compare(report, other)
        self.assertEqual(result["overall"]["mean_pp"], 25)
        other["sources"][0]["file_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare(report, other)
        for bad in (rows[:1], rows+rows, [rows[0], rows[1] | dict(frames=1)]):
            with self.assertRaises(ValueError):
                index_cases(report | dict(cases=bad))
