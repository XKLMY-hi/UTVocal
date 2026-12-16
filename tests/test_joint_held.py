from collections import Counter
from dataclasses import replace
import unittest

import numpy as np
import torch

from experiments import joint_held as he, joint_panel as jp, kodoku_data as kd
from tests.test_joint import target, fake_field
from utvocal import acoustic as am, analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.joint import anchor, recenter, sequence as seq, tract as tr, acoustics as ja
from utvocal.joint.recordings import Phone


def example_row(index, who="s"):
    r = target("nit", index, "test")
    events = tuple(kd.Event(p.start, p.stop, 60, (p.symbol,), ((p.start, p.stop),)) for p in r.phones[2:])
    return kd.Song(who+"__"+str(index), str(index)+who, r.samples, events, r.frames, r.f0)


class Fixed:
    def predict(self, items):
        return np.asarray([[m.start, m.start] for m in items])


class Anchoring(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_only_vowel_shapes_change(self):
        seqs = [Phone("_", 0, 3*HOP), Phone("a", 3*HOP, 37*HOP), Phone("k", 37*HOP, 51*HOP),
                Phone("u", 51*HOP, 63*HOP), Phone("N", 63*HOP, 80*HOP)]
        script = seq.encode(seqs, [60, 70, 62, 64, 68], 80)
        x = anchor.coverage(script)
        self.assertFalse(x[~script.vowels].any())
        self.assertEqual(x[24], 1.)
        self.assertAlmostEqual(x[3], .05**2*(3-2*.05), places=6)
        self.assertLess(x[57], 1.)
        prior = ja.Prior(ja.Model("guided", 48, (1,)), np.zeros((seq.COUNT, am.OUT)),
                         ja.Projection(fake_field()))
        bank = prior.projection.bank()
        y = prior.predict(script, bank)
        bias = anchor.Bias.estimate(prior, bank)
        np.testing.assert_array_equal(anchor.blend(y, script, bank, 0.), y)
        np.testing.assert_array_equal(bias.apply(y, script, 0.), y)
        for z in (anchor.blend(y, script, bank, 1.), bias.apply(y, script)):
            np.testing.assert_array_equal(z[~script.vowels], y[~script.vowels])
            np.testing.assert_array_equal(z[:, :ac.ENV.start], y[:, :ac.ENV.start])
            np.testing.assert_array_equal(z[:, ac.ENV.stop:], y[:, ac.ENV.stop:])
            self.assertGreater(np.abs((z-y)[:, ac.ENV]).max(), .001)
        full = anchor.blend(y, script, bank, 1.)
        np.testing.assert_allclose(full[24, ac.ENV], anchor.bounded(bank.vowels[70, 0]), atol=1.e-6)
        for value in (np.nan, -1., 2.):
            with self.assertRaises(ValueError):
                anchor.blend(y, script, bank, value)

    def test_bias_matches_stationary_prediction(self):
        seq0 = seq.encode((Phone("u", 0, 64*HOP),), [59], 64)
        prior = ja.Prior(ja.Model("guided", 48, (1, 2)), np.zeros((seq.COUNT, am.OUT)),
                         ja.Projection(fake_field()))
        bank = prior.projection.bank(np.random.default_rng(4).normal(0., .02, (tr.K, tr.N)))
        y = prior.predict(seq0, bank)
        bias = anchor.Bias.estimate(prior, bank)
        corrected = bias.apply(y, seq0)
        np.testing.assert_allclose(tr.zero_gain(corrected[24:40, ac.ENV].mean(0)), bank.vowels[59, 2],
                                   atol=1.e-5)

    def test_score_does_not_see_boundaries(self):
        row = example_row(1)
        q = he.Query.make(row, Fixed(), None)
        events = tuple(replace(e, bounds=((e.start+HOP, e.end-HOP),)) for e in row.events)
        r = he.Query.make(replace(row, events=events, frames=row.frames*0.), Fixed(), None)
        np.testing.assert_array_equal(q.score.tokens, r.score.tokens)
        self.assertFalse(np.array_equal(q.truth.tokens, r.truth.tokens))
        self.assertEqual(q.omitted, 0)
        with self.assertRaises(ValueError):
            he.clock(events[::-1], len(row.frames))

    def test_recenter_preserves_interior_motion_and_splits_same_note(self):
        phones = (Phone("a", 0, 50*HOP), Phone("a", 50*HOP, 100*HOP),
                  Phone("k", 100*HOP, 110*HOP), Phone("u", 110*HOP, 113*HOP))
        script = seq.encode(phones, [60, 60, 60, 60], 113)
        np.testing.assert_array_equal(recenter.boundaries(script), [0, 50, 100, 110, 113])
        bank = ja.Projection(fake_field()).bank()
        rng = np.random.default_rng(0)
        y = rng.normal(0., .02, (113, ac.CHANNELS)).astype(np.float32)
        y[:, ac.ENV] = anchor.bounded(y[:, ac.ENV])
        z = recenter.adjust(y, script, bank, 1.)
        np.testing.assert_array_equal(recenter.adjust(y, script, bank, 0.), y)
        np.testing.assert_array_equal(z[100:110], y[100:110])
        np.testing.assert_array_equal(z[:, ac.ENV.stop:], y[:, ac.ENV.stop:])
        def diff(x):
            return np.diff(tr.zero_gain(x[10:40, ac.ENV]), axis=0)
        np.testing.assert_allclose(diff(z), diff(y), atol=1.e-6)
        changed = y.copy()
        changed[50:100, ac.ENV] *= 2.
        np.testing.assert_array_equal(z[:50], recenter.adjust(changed, script, bank, 1.)[:50])
        self.assertLess(np.max(abs(z[-3:]-y[-3:])), .01)
        with self.assertRaises(ValueError):
            recenter.adjust(y, script, bank, 1.1)

    def test_query_gallery_and_missing_cell(self):
        songs = {str(i):he.Query.make(example_row(i), Fixed(), None) for i in range(3)}
        tab = he.test_windows(songs)
        keys = [k for k in songs for _ in tr.VOWELS]
        all_y = np.vstack([r["y"] for r in tab.values()])
        view = jp.gallery(keys, np.tile(np.arange(tr.K), 3), np.full(len(keys), 60), all_y)
        np.testing.assert_allclose(np.vstack([r["templates"] for r in tab.values()]), view)
        q = songs["0"]
        partial = {"0":q, "1":replace(songs["1"], phones=songs["1"].phones[:-1])}
        sub = he.test_windows(partial)
        self.assertNotIn("templates", sub["0"])
        self.assertIn("templates", sub["1"])
        result, loss = he.measured(q, sub["0"], q.frames)
        self.assertEqual(result["labels"]["total"], 0)
        self.assertEqual(len(loss), 5)
        self.assertEqual(result["scores"]["score"], 0.)

    def test_partition_separation(self):
        songs = {}
        for s in ("a", "b"):
            for i in range(4):
                row = example_row(i, s)
                row.frames[:, ac.PITCH] = -900.
                songs[row.key] = he.kd.observe(row, Counter())
        cases, rejected = he.groups(songs)
        self.assertFalse(rejected)
        for c in cases:
            self.assertNotEqual(c.singer, he.rival(c, cases).singer)
            self.assertIsNone(he.rival(c, [c]))
            self.assertEqual(c.full(fake_field()).shape, (5, 32))
            with self.assertRaises(ValueError):
                replace(c, references=c.references+c.targets).check()
