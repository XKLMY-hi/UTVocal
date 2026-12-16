from types import SimpleNamespace
import unittest

import numpy as np

from experiments import carrier_split as split, pitch_gallery as gallery, joint_bank as jb
from utvocal.joint import tract as tr


class GalleryTests(unittest.TestCase):
    def test_independent_means_leave_whole_query_role_out(self):
        rng = np.random.default_rng(449)
        targets = {(role,v):SimpleNamespace(envelope=rng.normal(size=tr.N))
                   for role in jb.ROLES for v in tr.VOWELS}
        layer = SimpleNamespace(targets=targets)
        same, other = gallery.libraries(layer)
        np.testing.assert_allclose(other[0], same[1:].mean(0))
        for v in tr.VOWELS:
            targets[next(iter(jb.ROLES)),v].envelope += rng.normal(0, 10, size=tr.N)
        updated, independent = gallery.libraries(layer)
        self.assertFalse(np.allclose(updated[0], same[0]))
        np.testing.assert_allclose(independent[0], other[0], atol=1e-12)
        self.assertFalse(np.allclose(independent[1], other[1]))

    def test_only_requested_centers_determine_observation(self):
        ctx = np.arange(96).reshape(2, -1)
        pitch = np.full(96, -600.)
        pitch[16:32] = 1200.
        pitch[64:72] = 0.
        matrix = gallery.matrix(SimpleNamespace(pitch=pitch), ctx)
        np.testing.assert_allclose(matrix[0], tr.operator(81.))
        np.testing.assert_allclose(matrix[1], .5*(tr.operator(69.)+tr.operator(63.)), atol=1e-15)
        x = np.random.default_rng(3).normal(size=(2, tr.N))
        a = gallery.clip_low(x, matrix)
        np.testing.assert_allclose(a, gallery.clip_low(x+5, matrix), atol=1e-12)

    def test_indistinguishable_and_inactive_do_not_win(self):
        x = np.zeros((3, tr.N))
        lib = np.ones((3,tr.K,tr.N))
        lib[:,2] = x
        lib[1,3] = x[1]
        scores = gallery.compare(x, np.array([True, True, False]), lib, 2)
        self.assertEqual([r["correct"] for r in scores], [True, False, False])
        self.assertEqual([r["nearest"] for r in scores], [tr.VOWELS[2], "_", "_"])
        self.assertEqual(scores[1]["margin"], 0.)
        with self.assertRaises(ValueError):
            gallery.compare(x, np.ones(3, bool), lib*np.nan, 2)

    def test_forbid_reusing_wrong_pcm_control(self):
        score = dict(db=2., margin=-1., nearest="o")
        prev = dict(hits=7, residual_db=1., scores={"independent/pcm/fixed":score})
        now = dict(hits=7, residual_db=1., scores={"independent/fixed":score, "matched/octave":score})
        split.check_frozen(prev, now)
        for change in (dict(hits=8), dict(residual_db=.5),
                       dict(scores={"independent/fixed":dict(score, nearest="i")})):
            with self.assertRaises(ValueError):
                split.check_frozen(prev, dict(now, **change))
