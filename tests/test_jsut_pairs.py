import dataclasses
import unittest

import numpy as np

from experiments import fit_attacks as attack, jsut_pairs as js, parallel_performance as perf
from utvocal.articulation import Mora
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
