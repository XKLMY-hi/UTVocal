import unittest

import numpy as np

from experiments import singer_data as ds, technique_conflicts as conflicts, technique_shifts as exp
from utvocal import singer_prior as sp


class ShiftTests(unittest.TestCase):
    def test_move_only_the_learned_change_and_keep_labels_fixed(self):
        rng = np.random.default_rng(87)
        x = rng.normal(size=(len(sp.MODES), len(sp.NOTES), sp.K, sp.N))
        prior = sp.SingerPrior(x[0], x, np.zeros((2, sp.K, 2)))
        alt = conflicts.reassign(prior, 1)
        np.testing.assert_array_equal(alt.population[0], x[0])
        np.testing.assert_allclose(alt.population[1, :, -1]-x[0, :, -1], x[1, :, 0]-x[0, :, 0])
        cases, keys = conflicts.cases()
        self.assertEqual(keys["belt/0.5/4"], "belt/0.5/0")
        answers = {name:{"pred":offset} for name, (offset, _) in cases.items()}
        row = dict(label=0, retrieval=answers, neutral_style=answers, same_style=answers)
        results = conflicts.summary([row])
        self.assertEqual(results["breathy/1"]["same_style"]["follows_prompt"], 4)
        self.assertEqual(results["breathy/1"]["same_style"]["kept"], 0)
        self.assertEqual(results["breathy/1"]["same_style"]["stable_decoy"], 4)

    def test_remove_ordinary_contrasts(self):
        rng = np.random.default_rng(257)
        base = rng.normal(size=(3, 5, sp.N))
        delta = rng.normal(size=base.shape)
        out = exp.project(base, delta)
        residual = base-base.mean(1, keepdims=True)
        np.testing.assert_allclose(out@residual.transpose(0, 2, 1), 0., atol=1.e-8)
        np.testing.assert_allclose(exp.project(base, out), out, atol=1.e-8)
        np.testing.assert_allclose(exp.project(base, residual), 0., atol=1.e-8)
        clipped = exp.bounded(delta)
        self.assertLessEqual(np.ptp(clipped, axis=2).max()*exp.rc.DB, 8.+1.e-7)
        np.testing.assert_allclose(clipped.mean(-1), 0., atol=1.e-8)

    def test_match_requires_two_present_pitch_matched_vowels(self):
        layout = (1, 2, len(sp.MODES), len(sp.NOTES), 5)
        targets = np.zeros((*layout, sp.N))
        pitch = np.zeros(layout)
        count = np.zeros(layout, dtype=int)
        count[:, 1, 0, 3] = [1, 1, 1, 1, 0]
        k = sp.MODES.index("belt")
        count[:, 1, k, 3] = [1, 0, 1, 1, 1]
        pitch[:, 1, k, 3] = [.1, .2, .501, -.5, 0.]
        panel = ds.Panel(("other",), targets, count, pitch)
        mask = exp.matched(panel, "belt")
        self.assertEqual(np.argwhere(mask).tolist(), [[0, 3, 0], [0, 3, 3]])
        with self.assertRaises(ValueError):
            exp.paired(panel, "belt")
