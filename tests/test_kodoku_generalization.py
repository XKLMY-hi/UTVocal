from dataclasses import replace
import json
import unittest

import numpy as np

from experiments import kodoku_data as kd, kodoku_generalization as study
from utvocal import analysis_v2 as ac, articulation as art, tuning
from utvocal.dsp import HOP, SR


def example():
    ev = (kd.Event(0, 24000, 69, ("a",), ((0, 20160),)),
          kd.Event(24000, 40800, 69, ("k", "o"), ((20160, 24000), (24000, 39600))),
          kd.Event(40800, 48000, 69, ("cl",), ((39600, 49200),)))
    frames = np.zeros((2*SR//HOP, ac.CHANNELS), np.float32)
    frames[:200, ac.ACTIVE] = 1
    frames[200:, ac.LEVEL] = -1
    f0 = np.zeros((196, 2), np.float32)
    f0[2, 0] = np.nan
    f0[12, 1] = 36
    f0[40] = 1200
    return kd.Song("s__song", "0"*64, SR, ev, frames, f0)


class ExternalTests(unittest.TestCase):
    def test_score_only_with_longer_audio(self):
        r = example()
        tuner = tuning.Tuner(((np.zeros((tuning.CHANNELS, 1)), np.zeros(1)),), {})
        s = study.pitch(r, tuner)
        self.assertEqual(s["coverage"]["notated"], 98)
        self.assertEqual(s["coverage"]["agreed"], 96)
        self.assertEqual(s["coverage"]["rest_voiced"], 98)
        self.assertEqual(s["octaves"], 1)
        self.assertEqual(s["systems"]["flat"]["all"]["within50"], 95)
        self.assertEqual(s["systems"]["flat"]["plain"]["frames"], 81)
        shifted = tuple(replace(n, bounds=tuple((a+960, b+960) for a, b in n.bounds)) for n in r.events)
        self.assertEqual(study.pitch(replace(r, events=shifted), tuner), s)
        aligned = study.alignment(r)
        self.assertEqual(aligned["outside"], 0)
        self.assertGreater(aligned["vowel_db"], aligned["pause_db"]+35)

    def test_supported_only_and_no_undefined_duration(self):
        r = example()
        for seq in (("v","a"), ("o","cl"), ("Edge","u"), ("GlottalStop","e"), ("cl",)):
            self.assertIsNone(study.item(replace(r.events[0], sequence=seq)))
        refs = {"":[0, 0, 0], "other":[-80, 0, 80]}
        model = art.Timing(np.zeros((art.CHANNELS, 2)), np.zeros((len(art.INITIALS), 2)))
        result = study.timing(r, refs, model)
        self.assertEqual((result["notes"], result["on_grid"], result["consonants"]), (2, 2, 1))
        self.assertEqual(result["systems"]["aligned"]["mean_ms"], 0)
        self.assertEqual(result["systems"]["beat"]["mean_ms"], 20)
        tuner = tuning.Tuner(((np.zeros((tuning.CHANNELS, 1)), np.zeros(1)),), {})
        x = replace(r, events=r.events[:1])
        records = [dict(singer=z.singer, notes=len(z.events), timing=study.timing(z, refs, model),
                        pitch=study.pitch(z, tuner)) for z in (r, x)]
        full = study.summarize(records)
        self.assertEqual(full["timing"]["duration_ms"]["aligned"]["songs"], 1)
        self.assertIsNone(study.summarize(records[1:])["timing"]["duration_ms"]["aligned"])
        json.dumps(full, allow_nan=False)

    def test_singer_paired_weights(self):
        rows = [dict(singer=k, one=v, two=4) for k, v in zip("aaab", [0, 1, 2, 9])]
        get = lambda r, k:r[k]
        out = study.compare(rows, get, "one", "two")
        self.assertEqual(out["means"], [5., 4.])
        self.assertEqual((out["singers"], out["lower"], out["delta"]), (2, 1, 1.))
        self.assertEqual(out, study.compare(rows[::-1], get, "one", "two"))
        with self.assertRaises(ValueError):
            study.compare([dict(singer="a", one=None, two=1)], get, "one", "two")
