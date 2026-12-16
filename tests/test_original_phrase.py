from dataclasses import replace
import unittest

import numpy as np

from experiments import original_phrase as task
from utvocal.dsp import HOP, SR
from utvocal.phrase import Phrase
from utvocal.score import Note, Unit


class OriginalPhraseTests(unittest.TestCase):
    def setUp(self):
        r = dict(start_sample=0, end_sample=44100, preutterance_ms=250., consonant_ms=375., overlap_ms=80.)
        a = Unit(Note("a", 69, 14400, 38400), r, 2400, 34800, 240, 2400)
        b = Unit(Note("b", 70, 38400, 86400), r, 32400, 86400, 2400, 1680)
        self.p = Phrase((a, b), (), 0, 2*SR, np.zeros(400, np.float32))

    def test_signed_pitch_and_numeric_paths(self):
        self.assertEqual(task.encode_pitch([0, 100, -100, -2048, 2047]), "AABk+cgAf/")
        for q in ([2048], [-2049], [], [np.inf], [[1.]]):
            with self.assertRaises(ValueError):
                task.encode_pitch(q)
        args, skip, size = task.command(self.p.units[1], self.p.pitch, 1, 0)
        self.assertEqual(args[0], "source1.wav")
        self.assertEqual(args[1], "out0_1.wav")
        self.assertEqual(args[-2], "!125")
        self.assertEqual(args[-1], "+c"*(size//HOP+1))
        self.assertEqual(skip, 6000)
        self.assertGreaterEqual(size, 60000)

    def test_overlap_and_silence_budget(self):
        p = self.p
        rows = task.spans(p)
        self.assertEqual([q[0] for q in rows], [None, 0, 1, None])
        self.assertEqual(rows[2][-1], 2400)
        self.assertEqual(sum(q[1]-q[-1] for q in rows), p.samples)
        with self.assertRaises(ValueError):
            task.spans(replace(p, units=(p.units[0], replace(p.units[1], fade_in=10))))
        a, b = [np.ones(u.end-u.start) for u in p.units]
        result = task.common_mix(p, [a, b])
        np.testing.assert_array_equal(result[:2400], 0.)
        np.testing.assert_array_equal(result[86400:], 0.)
        self.assertAlmostEqual(float(result.max()), np.sqrt(2.), places=5)
        self.assertTrue((a == 1.).all() and (b == 1.).all())
        with self.assertRaises(ValueError):
            task.common_mix(p, [a, b[:-2]])

    def test_equal_and_edited_pitch_curves(self):
        p = self.p
        curves = {key:p.pitch+(100. if key == "edit" else 0.) for key in task.MODES}
        t = np.arange(p.samples)/SR
        tone = {k:np.sin(2*np.pi*440.*2**(float(x[0])/1200.)*t) for k, x in curves.items()}
        for y in tone.values():
            y[:2400] = y[86400:] = 0.
        poor = dict(tone, edit=tone["auto"])
        doc = task.measure(p, curves, {"a":tone, "b":poor})
        self.assertEqual(doc["response"]["a"]["total"], doc["response"]["a"]["within_50"])
        self.assertEqual(doc["response"]["b"]["within_50"], 0)
        self.assertAlmostEqual(doc["response"]["b"]["common_mae"], 100.)
        with self.assertRaises(ValueError):
            task.measure(p, curves, {"a":dict(tone, edit=tone["edit"][:-1])})
