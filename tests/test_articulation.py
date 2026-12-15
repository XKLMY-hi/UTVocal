from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import fit_attacks as fit, performance_data as data
from utvocal import analysis_v2 as ac, articulation as art, japanese
from utvocal.dsp import SR
from utvocal.pretrain.nitech import Phone
from utvocal.score import Note, Score, read_ust, score_key


class ArticulationTests(unittest.TestCase):
    def test_known_kana_roman_and_unknown_lyrics(self):
        for s in ("きょ", "キョ", "- きょ", "a きょ", "?a キョ", "kyo"):
            self.assertEqual(japanese.phones(s), ("ky", "o"))
        self.assertEqual(japanese.phones("ん"), ("", "N"))
        self.assertEqual(japanese.phones("n あ"), ("", "a"))
        self.assertEqual(japanese.phones("そ"), ("s", "o"))
        for s in ("", "x る", "あい", "noise", "a く_suffix"):
            self.assertIsNone(japanese.phones(s))
        with self.assertRaises(ValueError):
            art.from_score(Score((Note("声", 64, 0, 100),), 100))

    def test_two_clocks_ignore_trailing_closure_breath_or_second_vowel(self):
        spans = (Phone("pau", 0, 4200, 0, 4800, None),
                 Phone("k", 4200, 5500, 4800, 9600, 61),
                 Phone("a", 5500, 8800, 4800, 9600, 61),
                 Phone("cl", 8800, 9700, 4800, 9600, 61),
                 Phone("a", 9700, 11600, 9600, 14400, 61),
                 Phone("N", 11600, 12500, 9600, 14400, 61),
                 Phone("br", 12500, 14400, 9600, 14400, 61))
        song = data.Song("001", 14400, "a"*64, spans, np.zeros((60, ac.CHANNELS)))
        song.check()
        r = fit.attacks(song)
        self.assertEqual((len(r.items), r.multi), (2, 1))
        np.testing.assert_array_equal(r.truth, [[4200, 5500], [9700, 9700]])
        moved = tuple(replace(p, start=p.start+100, stop=p.stop+100) for p in spans)
        s = fit.attacks(replace(song, phones=moved))
        np.testing.assert_array_equal(art.design(s.items), art.design(r.items))
        np.testing.assert_array_equal(s.truth-r.truth, 100)
        with self.assertRaises(ValueError):
            replace(song, phones=spans[1:]).check()
        self.assertEqual(song.frame_times()[0], 120)
        self.assertEqual(len(song.frame_times()), len(song.frames))

    def test_projection_preserves_note_order_even_with_large_offsets(self):
        r = [art.Mora(0, 5000, 41, "k", "a"), art.Mora(5000, 5010, 43, "s", "i"),
             art.Mora(5010, 5400, 35, "", "N"), art.Mora(5401, 5482, 33, "n", "o")]
        rng = np.random.default_rng(360)
        for _ in range(100):
            p = art.project(r, rng.normal(size=(4, 2))*1e3)
            self.assertTrue((p[:-1, 1] < p[1:, 0]).all())
            self.assertTrue((p[:, 0] <= p[:, 1]).all())
            self.assertEqual(p[2, 0], p[2, 1])
            self.assertGreaterEqual(p[3, 0], 5400)
            self.assertTrue((p[:, 1] < [u.end for u in r]).all())
        with self.assertRaises(ValueError):
            art.project(r, np.full((4, 2), np.nan))
        with self.assertRaises(ValueError):
            art.design(r[::-1])

    def test_predict_without_targets_or_bank_and_round_trip(self):
        score = read_ust(Path("examples/sora.ust"))
        items = art.from_score(score)
        start = np.array([m.start for m in items])[:, None]
        annotations = np.array([[-2304, 720] if m.initial else [0, 0] for m in items])
        obs = fit.Attacks("001", items, start+annotations, 0)
        model = fit.fit([obs], 10., 12.)
        np.testing.assert_array_equal(model.predict(items), obs.truth)
        result = model.preview(score)
        self.assertEqual((result["samples"], len(result["notes"])), (5*SR, 8))
        self.assertEqual(result["score_sha256"], score_key(score))
        self.assertEqual(result["notes"][0]["nucleus_sample"], 12720)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"timing.json"
            model.save(path, {})
            self.assertEqual(art.Timing.load(path).preview(score), result)
            with self.assertRaises(FileExistsError):
                model.save(path, {})

    def test_performance_partition(self):
        roles = data.split()
        self.assertEqual([len(roles[k]) for k in ("train", "valid", "test")], [19, 6, 6])
        self.assertEqual(len(set(sum(roles.values(), []))), 31)
        self.assertIn("059", roles["valid"])
        self.assertIn("020", roles["test"])
