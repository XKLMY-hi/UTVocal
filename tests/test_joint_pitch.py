from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments import joint_pitch as fit, pitch_octave as octave
from utvocal import acoustic as am
from utvocal.articulation import Mora
from utvocal.dsp import SR, HOP
from utvocal.joint import intonation as it


class JointPitch(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.units = am.units((Mora(0, 12000, 57, "", "e"), Mora(12000, 27000, 62, "s", "u"),
                               Mora(30000, 48000, 60, "m", "a")))
        weights = np.random.default_rng(504).normal(0., .05, (2, it.CHANNELS))
        self.model = it.Model(weights, {})

    def test_clock_and_transposition(self):
        u = self.units
        before = self.model.predict(u, SR, 0)
        up = tuple(replace(x, note=replace(x.note, midi=x.note.midi+12)) for x in u)
        np.testing.assert_array_equal(it.design(u, SR, 0), it.design(up, SR, 0))
        np.testing.assert_allclose(before+1200., self.model.predict(up, SR, 0), atol=.0003)
        y = self.model.predict(u, SR, HOP*5)
        np.testing.assert_array_equal(before, y[5:])
        np.testing.assert_array_equal(before[125:], self.model.predict(u[2:], SR, 0)[125:])
        np.testing.assert_array_equal(before[:112], self.model.predict(u[:2], SR, 0)[:112])
        self.assertTrue((it.design(u, SR, 0)[113:125] == 0.).all())
        self.assertGreater(abs(self.model.predict(u, SR, 0, style=1)-before).max(), .1)

    def test_input_and_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"model.json"
            self.model.save(file)
            read = it.Model.load(file)
            np.testing.assert_array_equal(self.model.weights, read.weights)
            with self.assertRaises(FileExistsError):
                read.save(file)
        for x in (True, np.nan, -1., 1.1, "0", []):
            with self.assertRaises(ValueError):
                self.model.predict(self.units, SR, 0, style=x)
        for u in ((), tuple(reversed(self.units)), (self.units[0], self.units[0])):
            with self.assertRaises(ValueError):
                self.model.predict(u, SR, 0)
        with self.assertRaises(ValueError):
            it.Model(np.zeros((3, it.CHANNELS)), {})

    def test_inference_is_neutral_without_informative_evidence(self):
        s = np.ones(200)*55.
        self.assertEqual(it.infer([]), .5)
        self.assertEqual(it.infer([(s, s, s)]), .5)
        self.assertEqual(it.infer([(s+1200., -s, s)]), .5)
        self.assertGreater(it.infer([(s, -s, s)]), .98)
        self.assertLess(it.infer([(-s, -s, s)]), .02)
        self.assertGreater(it.infer([(s, -s, s)]), it.infer([(s[:1], -s[:1], s[:1])]))
        with self.assertRaises(ValueError):
            it.infer([(s, s[:-1], s)])

    def test_robust_fitting_equalizes_sources(self):
        def panel(n, target):
            x = torch.ones(n, 1)
            return fit.Examples(x, torch.full((n,), float(target)), torch.full((n,), 1./n))
        a, b = panel(7, -.2), panel(900, .4)
        self.assertAlmostEqual(fit.solve([a, b], .0003)[0], .1, places=4)
        b.y[42] = 9000.
        self.assertAlmostEqual(fit.solve([a, b], .0003)[0], .1, places=3)
        with self.assertRaises(ValueError):
            fit.solve([a], 0.)

    def test_octave_spectral_evidence_and_disagreement(self):
        grid = np.array([[0, SR//2, 57], [SR//2, SR, 57]])
        f0 = np.zeros((96, 2))
        f0[7:10, 1] = 100.
        t, hz, row = octave.selected(grid, f0)
        self.assertEqual(row["selected"], 2)
        self.assertEqual(row["offset"], 1)
        self.assertEqual(row["windows"], 65)
        evidence = octave.proof(np.sin(np.arange(SR)*440.*2*np.pi/SR), t, hz)
        self.assertEqual(evidence["measured"]["clear"], 2)
        self.assertEqual(evidence["half"]["clear"], 0)
        with self.assertRaises(ValueError):
            octave.selected(grid, np.full_like(f0, np.nan))
