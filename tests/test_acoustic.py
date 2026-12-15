import unittest
import numpy as np
import torch

from experiments import train_acoustic as train
from utvocal import acoustic as am, analysis_v2 as ac
from utvocal.articulation import Mora
from utvocal.dsp import HOP, SR


class AcousticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.items = (Mora(2400, 14400, 60, "s", "o"), Mora(14400, 38400, 64, "r", "a"),
                      Mora(40800, SR, 64, "", "N"))
        self.marks = np.array([[240, 3120], [12720, 15240], [40800, 40800]])
        self.plan = am.design(self.items, self.marks, SR)
        self.output = np.zeros((200, am.OUT))
        self.output[:, :2] = [-.6, .9]
        self.output[:, 2:34] = np.linspace(0., -.75, 32)

    def test_phonetic_clock_and_consonant_before_the_beat(self):
        p = self.plan
        self.assertEqual(p.features.shape, (SR//HOP, am.INPUT))
        self.assertFalse(p.features[~p.on].any())
        self.assertFalse(p.on[0])
        self.assertTrue(p.consonant[1:13].all())
        self.assertFalse(p.consonant[13])
        self.assertEqual(p.index[52], 0)
        self.assertEqual(p.index[53], 1)
        self.assertFalse(p.on[160:170].any())
        self.assertTrue(p.on[170:].all())
        self.assertTrue((p.state[~p.on] == 0).all())
        self.assertTrue((p.state[p.consonant] < len(am.INITIALS)).all())

    def test_rests_band_conservation_and_separate_pitch_override(self):
        before = am.controls(self.output, self.plan)
        edited = am.design(self.items, self.marks, SR, pitch=self.plan.pitch+700)
        after = am.controls(self.output, edited)
        np.testing.assert_array_equal(self.plan.features, edited.features)
        rest = ~edited.on
        self.assertFalse(after[rest, ac.ACTIVE].any())
        self.assertLess(np.exp(after[rest, ac.LEVEL]*5).max(), 1.e-5)
        np.testing.assert_array_equal(before[:, :ac.PITCH], after[:, :ac.PITCH])
        np.testing.assert_allclose(after[~rest, ac.PITCH]-before[~rest, ac.PITCH], 700., atol=.001)
        np.testing.assert_allclose(np.exp(after[:, ac.BANDS]*10).sum(1),
                                   np.exp(after[:, ac.LEVEL]*10), rtol=5.e-6)
        np.testing.assert_allclose(am.target(after)[~rest, :34], self.output[~rest, :34], atol=1.e-6)

    def test_malformed_or_overlapping_timeline_is_rejected(self):
        for value in [self.marks.astype(float), self.marks[1:], self.marks[::-1]]:
            with self.assertRaises(ValueError):
                am.design(self.items, value, SR)
        for value in (np.zeros(10), np.full(200, np.nan), np.full(200, 5801)):
            with self.assertRaises(ValueError):
                am.design(self.items, self.marks, SR, pitch=value)
        with self.assertRaises(ValueError):
            am.controls(np.full_like(self.output, np.inf), self.plan)

    def test_pre_roll_and_exact_sample_count(self):
        notes = (Mora(0, 18002, 64, "k", "o"),)
        p = am.design(notes, [[-3600, 0]], 18002, lead=3600)
        self.assertEqual(p.on.shape, (91,))
        self.assertEqual(int(p.consonant.sum()), 15)
        self.assertFalse(p.on[-1])

    def test_training_only_table_and_finite_update(self):
        p = am.controls(self.output, self.plan)
        r = train.Row("example", self.plan, self.plan.on.copy(), p)
        table = train.templates([r])
        self.assertEqual(table.shape, (am.STATES, am.OUT))
        expected = am.AcousticPrior(table).predict(self.plan, use_model=False)
        self.assertLess(train.measure(r, expected)["score"], 1.e-5)
        rng = train.Batches([r], table, 64, 21)
        x, y, w = rng.take(2, "cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(421)
            model = am.AcousticModel(24, [1, 2])
            z = model(x)
            self.assertEqual(z.shape, y.shape)
            loss = train.loss(z, y, w)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertGreater(float(loss.detach()), 0.)
