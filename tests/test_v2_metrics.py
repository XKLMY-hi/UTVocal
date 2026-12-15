"""Numerical checks need no weights, artist material, network, or optional Parquet reader."""
import unittest

import numpy as np

from experiments import compare_vowels_v2 as vowel, lem_probe as lem, material_audit as material
from experiments.audit_v2 import trajectory_stats
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.pretrain.audit import inspect_frames, high_band


class MetricTests(unittest.TestCase):
    def test_ties_and_correct_pairing(self):
        refs = np.eye(5)
        test = refs.copy()
        test[[0, 2]] = test[[2, 0]]
        test[1] = 0
        guesses = vowel.results(refs, {"V":refs, "k":test})["k"]
        self.assertEqual([g["pred"] for g in guesses], [2, -1, 0, 3, 4])
        fixed = vowel.results(refs, {"V":refs, "k":refs})["k"]
        rows = [dict(prediction={"v1/0/own":a, "v2/0/own":b}, pitch={})
                for a, b in zip(guesses, fixed)]
        record = vowel.summarize(rows)["retrieval"]["v2/0/own"]
        self.assertEqual((record["correct"], record["fixed"], record["lost"]), (5, 3, 0))
        np.testing.assert_array_equal(lem.classify(test, refs), [2, -1, 0, 3, 4])

    def test_centered_labels(self):
        row = dict(language="ja", recording_key=lem.QUERY[0], speaker=lem.COLORS[0], origin="organic",
                   licence="CC-BY-4.0", synthetic=False, review_status="reviewed", split="train",
                   note_seq="rest A3 A3 A3 A3 A3 A3 rest", ph_seq="SP a a a a a a SP",
                   ph_dur=" ".join(["0.4"]*8), duration_s=3.2)
        self.assertEqual(lem.index(row), ("query", 0, 0, 4))
        self.assertEqual(lem.centers(row, "a")[0], round(.6*SR))
        self.assertIsNone(lem.index(dict(row, language="en")))
        with self.assertRaises(ValueError):
            lem.index(dict(row, synthetic=True))
        with self.assertRaises(ValueError):
            lem.index(dict(row, split="validation"))
        with self.assertRaises(ValueError):
            lem.centers(row, "o")

    def test_texture_detects_delay_and_gain(self):
        wave = np.zeros(SR//2)
        wave[SR//8:SR//4] = np.random.default_rng(9).normal(size=SR//8)
        original = material.texture(wave, wave)
        self.assertEqual(original["shape_tv"], 0.)
        self.assertEqual(original["spectral_convergence"], 0.)
        self.assertEqual(original["contour_l1"], 0.)
        changed = material.texture(wave, .5*np.roll(wave, SR//100))
        self.assertAlmostEqual(changed["gain_error_db"], 6.02059991, places=6)
        for q in [10, 50, 90]:
            self.assertEqual(changed[f"t{q}_error_ms"], 10)

    def test_pitch_counts_dropouts(self):
        x = np.zeros(SR)
        out = trajectory_stats(x, np.zeros(SR//HOP))
        for stats in out.values():
            self.assertEqual(stats["hits"], 0)
            self.assertEqual(stats["detected"], 0)
            self.assertEqual(stats["frames"], 96)
            self.assertIsNone(stats["p95_cents"])

    def test_native_band_and_controls(self):
        wave = (.3*np.sin(2*np.pi*np.arange(SR)*22600/SR)).astype("float32")
        bands = high_band(wave)
        self.assertGreater(np.median(bands["22050-24000"]), -.01)
        self.assertLess(np.median(bands["16000-20000"]), -80)
        params = ac.analyze(wave, "material")
        row = {"id":"example", "mode":"material"}
        inspect_frames(row, params)
        params[5, ac.BANDS] = -10
        with self.assertRaises(ValueError):
            inspect_frames(row, params)
