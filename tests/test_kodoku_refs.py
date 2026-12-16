from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from experiments import kodoku_refs as study
from tests.test_kodoku_generalization import example
from utvocal import analysis_v2 as ac, bank_timbre as bank
from utvocal.timbre import centered
from utvocal.vowel_prior import VOWELS


class ReferenceTests(unittest.TestCase):
    def test_crop_within_recorded_labels_and_pitch_range(self):
        r = example()
        r.frames[:, ac.STRENGTH] = 1.
        counts = Counter()
        a, b = study.observe(r, counts)
        self.assertEqual([a.ref.vowel, b.ref.vowel], ["a", "o"])
        self.assertNotEqual(a.ref.source, b.ref.source)
        self.assertTrue(a.ref.start+bank.WINDOW <= 84 <= 100 <= b.ref.start)
        r.frames[:84, ac.PITCH] = 101.
        self.assertEqual([x.index for x in study.observe(r, counts)], [1])
        r.frames[:, ac.STRENGTH] = .6
        self.assertFalse(study.observe(r, counts))

    def test_group_melody_exclusion_and_duplicate_protection(self):
        songs = {"s__One_song":[], "s__onesong":[], "s__another":[]}
        for _, _, a, b in study.partitions(songs):
            self.assertFalse(set(a) & set(b))
            self.assertEqual("s__One_song" in a, "s__onesong" in a)
        with self.assertRaises(ValueError):
            list(study.partitions({"s__One_song":[], "s__onesong":[]}))
        r = example()
        r.frames[:, ac.STRENGTH] = 1.
        obs = study.observe(r, Counter())
        with self.assertRaises(ValueError):
            list(study.panels({"s__first":obs, "s__second":obs}))

    def test_five_vowels_equal_recording_weight(self):
        s = example()
        s.frames[:, ac.STRENGTH] = 1.
        r = study.observe(s, Counter())[0]
        x = np.arange(32)/32.
        a = [replace(r, ref=replace(r.ref, vowel=v)) for v in VOWELS]
        b = [replace(o, song="s__other", ref=replace(o.ref, envelope=x)) for o in a]
        table, bins = study.cells(a*5+b)
        self.assertEqual(bins, [69])
        self.assertEqual(study.cells(a[1:])[1], [])
        truth, n = study.targets(table, 69)
        np.testing.assert_allclose(truth, np.tile(centered(x/2), (5, 1)))
        self.assertEqual(n, [6]*5)

    def test_identity_matching_controls_both_pitches_and_fold(self):
        x = centered(np.eye(5, 32))
        y = x[:, ::-1]
        self.assertEqual(study.measures(x, x)["vowels"], 5)
        self.assertEqual(study.measures(x, 0*x)["vowels"], 0)
        rows = [dict(singer=k, fold=f, target=t, source=s) for k, f, t, s in
                [("a",0,60,69), ("b",0,60,69), ("c",1,60,69), ("d",0,60,66), ("e",0,63,69)]]
        truth = [x, y, y, x, y]
        heads = [dict(correct=t, bare=x, inverted=t[:, ::-1]) for t in truth]
        paired = study.identity(rows, heads, truth)
        self.assertEqual(len(paired), 1)
        summary = study.paired_summary(paired)
        self.assertEqual([summary["systems"][k]["win"] for k in ("correct","bare","inverted")], [1,.5,0])
        self.assertFalse(study.sensitivity(rows, heads))
        rows[3]["singer"] = "a"
        stats = study.sensitivity(rows, heads)
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["systems"]["bare"]["sd"], 0)
