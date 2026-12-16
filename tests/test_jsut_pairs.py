import dataclasses
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import fit_attacks as attack, jsut_pairs as js, parallel_performance as perf
from experiments import parallel_identity as identity, parallel_wave as wave
from utvocal.articulation import Mora
from utvocal.dsp import HOP, SR
from utvocal.pretrain.nitech import Phone


class ParallelSongTests(unittest.TestCase):
    def test_validate_both_symbol_and_midi_but_keep_notated_clock(self):
        phones = [Phone("pau", 0, 3600, 0, 4800, None),
                  Phone("k", 3600, 5100, 4800, 24000, 67),
                  Phone("a", 5100, 24000, 4800, 24000, 67)]
        data = ("0 750000 x-pau+k/E:xx]rest\n"
                "750000 900000 pau-k+a/E:67]note\n"
                "900000 5000000 k-a+x/E:67]note")
        result = js.align(data, phones, 24060)
        self.assertEqual(result[2].start, 4320)
        self.assertEqual(result[2].score_start, 4800)
        for old, new in (("-k+", "-s+"), (":67]", ":66]"), (" 900000 ", " 900200 ")):
            with self.assertRaises(ValueError):
                js.align(data.replace(old, new), phones, 24060)
        with self.assertRaises(ValueError):
            js.align(data, phones, 24500)
        with self.assertRaises(ValueError):
            js.align(data.splitlines()[0], phones, 24060)

    def test_remove_global_delay_only_in_post_hoc_diagnostic(self):
        x = attack.Attacks("034", (Mora(4800, 24000, 67, "k", "a"),), np.array([[3600, 5100]]), 0)
        y = dataclasses.replace(x, truth=x.truth+1440)
        report = perf.contrast([x], [y])["summary"]
        self.assertAlmostEqual(report["mean_abs_ms"], 30.)
        self.assertAlmostEqual(report["centered_ms"], 0.)
        with self.assertRaises(ValueError):
            perf.contrast([x], [dataclasses.replace(y, key="001")])
        with self.assertRaises(ValueError):
            perf.contrast([x], [dataclasses.replace(y, items=())])

    def test_excluded_song_and_unique_parts(self):
        score_ids = sum(js.keys().values(), [])
        self.assertNotIn("045", score_ids)
        self.assertEqual(len(score_ids), len(set(score_ids)))
        self.assertEqual(len(score_ids), 26)

    def test_matched_references_never_share_source_song(self):
        ref = SimpleNamespace(midi=65.)
        available = [identity.Pair(k, 0, 65, i, (ref, ref)) for k in js.keys()["train"] for i in range(5)]
        choices = identity.sample_support(available, 12)
        self.assertEqual(choices, identity.sample_support(available, 12))
        for row in choices:
            self.assertEqual(len({g.key for g in row}), 5)
            self.assertEqual([g.label for g in row], list(range(5)))
        other = dataclasses.replace(available[0], key=js.keys()["test"][0])
        with self.assertRaises(ValueError):
            identity.sample_support(available+[other], 1)

    def test_assignments_ties_and_swaps(self):
        a = np.stack([np.eye(5), -np.eye(5)])
        for values, expected in ((a[None], 1.), (a[::-1][None], 0.), (np.zeros_like(a[None]), .5)):
            result = identity.comparison(a, values)
            np.testing.assert_allclose(result["assignment"], expected)
            np.testing.assert_allclose(result["jsut_win"], expected)
            np.testing.assert_allclose(result["direction"], expected*2.-1.)
        with self.assertRaises(ValueError):
            identity.comparison(a, a[None, :, 1:])

    def test_remeasurement_no_cross_crop_contamination(self):
        t = np.arange(wave.FRAMES*HOP)/SR
        y = .3*np.sin(2*np.pi*np.array([440., 220.])[:, None]*t)
        target = np.broadcast_to(np.array([0., -1200.])[:, None], (2, wave.FRAMES))
        features, ok, hit, octave = wave.analyze(y, target)
        self.assertTrue(ok.all() and not octave.any())
        np.testing.assert_allclose(hit, 1.)
        np.testing.assert_allclose(wave.analyze(y[:1], target[:1])[0], features[:1], atol=1.e-6)
        ctx = wave.context(np.arange(16)[None], 16)
        np.testing.assert_array_equal(ctx[0, 16:32], np.arange(16))
        with self.assertRaises(ValueError):
            wave.context(np.arange(16)[None], 15)
