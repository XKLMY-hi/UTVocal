import unittest
from dataclasses import replace

import numpy as np

from utvocal.gen2 import diction as dc
from utvocal.gen2 import levels as lv
from utvocal.gen2 import performer, session


class LevelsTests(unittest.TestCase):
    def setUp(self):
        self.notes = (
            dc.Syllable(0, 12000, 62, "s", "o"),
            dc.Syllable(12000, 36000, 67, "r", "a"),
            dc.Syllable(43200, 72000, 69, "", "u"),
        )
        self.marks = np.asarray([(-2600, 40), (10900, 12100), (43200, 43200)])
        self.matrix = np.zeros((lv.DIM, len(lv.POSITIONS)))

    def test_center_and_relative_shape_are_separate(self):
        self.matrix[0] = [1.0, -0.5, 2.0, 0.3, -1.0]
        net = lv.Accents(self.matrix)
        self.matrix[:] = 0.0
        y = net.predict(self.notes, self.marks)
        np.testing.assert_allclose(y, np.tile([1.0, -0.5, 0.0, 0.3, -1.0], (3, 1)), atol=1.0e-12)
        self.assertFalse(net.projection.flags.writeable)
        np.testing.assert_array_equal(
            lv.Accents(self.matrix).predict(self.notes, self.marks), np.zeros_like(y)
        )

    def test_pitch_offset_and_pad(self):
        before = lv.inputs(self.notes, self.marks)
        self.assertEqual(before.shape, (len(self.notes), lv.DIM))
        later = tuple(
            replace(n, start=n.start + 2700, end=n.end + 2700, midi=n.midi - 7) for n in self.notes
        )
        np.testing.assert_array_equal(before, lv.inputs(later, self.marks + 2700))
        change = list(self.notes)
        change[1] = replace(change[1], nucleus="i")
        self.assertFalse(np.array_equal(before, lv.inputs(change, self.marks)))

    def test_edit_on_one_note(self):
        y = np.ones((3, 5))
        changed = lv.edit(y, 1, gain=2.0, slope=-4.0)
        np.testing.assert_array_equal(y, np.ones_like(y))
        np.testing.assert_array_equal(changed[[0, 2]], y[[0, 2]])
        np.testing.assert_allclose(changed[1, [0, 2, 4]], [5.0, 3.0, 1.0])
        self.assertTrue((np.diff(changed[1]) < 0).all())

    def test_editor_passes(self):
        p = performer.Planner().eval()
        c = dc.Diction().eval()
        plain = session.Expert(p, c).propose(self.notes, 72000)
        self.assertIsNone(plain.syllable_db)
        with self.assertRaises(ValueError):
            plain.accent(1, gain=2.0)
        proposal = session.Expert(p, c, accents=lv.Accents(self.matrix)).propose(self.notes, 72000)
        changed = proposal.accent(0, slope=6.0)
        self.assertEqual(changed.score_id, plain.score_id)
        np.testing.assert_array_equal(plain.marks, changed.marks)
        np.testing.assert_array_equal(plain.performance.pitch, changed.performance.pitch)
        self.assertIs(proposal.performance, changed.performance)
        self.assertEqual(changed.syllable_db[0, 0], -3.0)
        self.assertFalse(proposal.syllable_db.any())
        mask = changed.performance.active.copy()
        painted = changed.edited(np.zeros_like(mask, float), mask)
        np.testing.assert_array_equal(painted.syllable_db, changed.syllable_db)

    def test_invalid_inputs(self):
        for marks in [
            self.marks[:2],
            self.marks.astype(float),
            self.marks[:, ::-1],
            np.array([[-2, 5], [3, 6], [7, 8]]),
            self.marks + 60000,
        ]:
            with self.assertRaises(ValueError):
                lv.inputs(self.notes, marks)
        for m in [self.matrix[:-1], self.matrix + np.nan, self.matrix.astype(bool)]:
            with self.assertRaises(ValueError):
                lv.Accents(m)
        for i, g in [(False, 1.0), (3, 1.0), (-1, 1.0), (0, False), (0, 12.01), (1, np.nan)]:
            with self.assertRaises(ValueError):
                lv.edit(np.zeros((3, 5)), i, gain=g)
        with self.assertRaises(ValueError):
            lv.edit(np.full((3, 5), 29.0), 2, gain=3.0)


if __name__ == "__main__":
    unittest.main()
