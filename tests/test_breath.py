from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import assess_breath, train_breath as tb
from tests.test_joint import target
from utvocal.articulation import Mora
from utvocal.dsp import SR, HOP
from utvocal.joint import phrasing as ph, sequence as seq
from utvocal.joint.recordings import Phone


def sequence():
    return (Mora(0, SR, 71, "k", "u"), Mora(SR, SR*2, 68, "s", "a"),
            Mora(2*SR+4000, 3*SR, 70, "", "i"), Mora(SR*3, 4*SR, 68, "t", "e"))


def marks():
    return np.array([[-3613, 240], [SR-3000, SR+1500], [SR*2+4000]*2, [SR*3-4000, SR*3]])


def model():
    return ph.Model("context", np.r_[1., np.zeros(ph.width("context"))], np.array([.07, .30]), .6)


class BreathTests(unittest.TestCase):
    def test_symbols_do_not_move_notes_or_preutterance(self):
        length = 4*SR+71
        items = sequence()
        offsets = marks()
        base = seq.proposed(items, offsets, length, lead=3613)
        m = model()
        values = m.predict(items, offsets)
        self.assertEqual(list(values), [round(.37*SR)-3000, 0, round(.07*SR+.30*(SR-4000))-4000, 0])
        predicted = ph.timeline(items, offsets, length, values, lead=3613)
        self.assertEqual(len(predicted.tokens), len(base.tokens))
        np.testing.assert_array_equal(predicted.midi, base.midi)
        np.testing.assert_array_equal(predicted.on, base.on)
        n = np.flatnonzero(predicted.state != base.state)
        self.assertLessEqual(abs(len(n)-sum(values)/HOP), 2.)
        self.assertTrue((predicted.state[n] == seq.BREATH).all())
        self.assertTrue(base.vowels[n].all())
        manual = m.predict(items, offsets, flags=[False, False, True, False])
        self.assertEqual(manual[0], 0)
        self.assertEqual(manual[2], values[2])
        none = ph.timeline(items, offsets, length, np.zeros(len(items), int), lead=3613)
        for key in ("tokens", "midi", "features"):
            np.testing.assert_array_equal(getattr(none, key), getattr(base, key))

    def test_reject_unsafe_insertion(self):
        for bad in ([1, 1, 1, 0], [0, 0, 0, 1], [SR, 0, 0, 0], [0., 0., 0., 0.], [-1, 0, 0, 0]):
            with self.assertRaises(ValueError):
                ph.timeline(sequence(), marks(), SR*4, bad, lead=4000)
        with self.assertRaises(ValueError):
            model().predict(sequence(), marks(), flags=[False, True, False, False])
        with self.assertRaises(ValueError):
            assess_breath.alternatives(model(), None, sequence(), np.array([.2, .1, .0, .0]))
        with self.assertRaises(ValueError):
            replace(model(), threshold=np.nan)
        notes = (Mora(0, 5000, 65, "", "e"), Mora(5000, SR, 66, "", "i"))
        np.testing.assert_array_equal(model().predict(notes, [[0, 0], [5000, 5000]]), [0, 0])

    def test_time_shift_and_transposition_do_not_change_probability(self):
        notes = sequence()
        other = [replace(x, midi=x.midi-5, start=x.start+SR, end=x.end+SR) for x in notes]
        for mode in ph.CONTEXTS:
            np.testing.assert_allclose(ph.features(notes, mode), ph.features(other, mode), atol=1.e-12)
            self.assertTrue(np.isfinite(ph.features(notes[:1], mode)).all())
        p = model().probability(notes)
        self.assertGreater(p[0], .5)
        self.assertEqual(p[1], 0.)
        self.assertEqual(p[-1], 0.)

    def test_connected_labels_and_calibration(self):
        phones = (Phone("a", 0, SR-6000), Phone("br", SR-6000, SR),
                  Phone("e", SR, 2*SR-8000), Phone("AP", 2*SR-8000, 2*SR+1000))
        r = replace(target("nit", 3), phones=phones)
        lead = tb.labels(r, sequence())
        np.testing.assert_allclose(lead, [.125, 0., 0., 0.])
        stats = tb.metrics(np.asarray([True, True, False]), np.asarray([.9, .3, .95]), .50)
        self.assertEqual(stats["f05"], .5)
        self.assertEqual(stats["extra"], 1)
        examples = [tb.Example(s+str(i), s, "train", sequence(), lead) for s in tb.ex.TRAIN for i in range(4)]
        chosen = tb.candidates(examples)[0]
        value = tb.fit(examples, chosen)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"test.json"
            value.save(path, {"data":"fake"})
            other, proof = ph.Model.load(path)
            self.assertEqual(proof["data"], "fake")
            np.testing.assert_array_equal(value.probability(sequence()), other.probability(sequence()))
        with self.assertRaises(ValueError):
            tb.fit(examples+[replace(examples[0], name="valid", split="valid")], chosen)
        with self.assertRaises(ValueError):
            tb.fit(examples+[replace(examples[0], name="other", singer="acv001")], chosen)
        with self.assertRaises(ValueError):
            tb.evaluate(examples, value)
