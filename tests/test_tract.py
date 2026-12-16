from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import fit_tract, frequency_data as fd, japanese_field as jp, measure_tract, probe_tract
from tests.test_aligned import piece
from utvocal import bank_timbre
from utvocal.joint import tract as tr


def field(harmonic=True):
    rng = np.random.default_rng(45)
    return tr.Field(tr.zero_gain(rng.normal(0., .15, (tr.K, tr.B, tr.N))), harmonic=harmonic)


def references():
    rng = np.random.default_rng(121)
    return [bank_timbre.Reference(v, 57.+i, rng.normal(0., .18, tr.N), str(i), i, 16, .99, 11.)
            for i, v in enumerate(tr.VOWELS)]


class RegisterField(unittest.TestCase):
    def test_observer_respects_harmonic_grid(self):
        x = np.log(tr.FREQ)
        self.assertEqual(tr.operator(69).shape, (tr.N, tr.N))
        self.assertEqual(tr.operator([69, 72]).shape, (2, tr.N, tr.N))
        y = tr.operator(69)@x
        np.testing.assert_allclose(y[:3], y[0], atol=1.e-12)
        h = np.maximum(1., tr.FREQ/440.)
        freq = np.arange(1, 17)*440.
        actual = np.interp(h, np.arange(1, 17), np.interp(freq, tr.FREQ, x))
        np.testing.assert_allclose(y, actual-actual.mean(), atol=1.e-12)
        np.testing.assert_allclose(tr.operator(75)@(x+2.), tr.operator(75)@x, atol=1.e-12)
        np.testing.assert_allclose(tr.operator(57, harmonic=False)@x, tr.zero_gain(x), atol=1.e-12)
        with self.assertRaises(ValueError):
            tr.operator(np.inf)
        with self.assertRaises(ValueError):
            tr.Prior(noise=0.)

    def test_fit_nuisance_elimination_matches_full_ridge(self):
        x = np.array([48., 54., 66., 69., 77.])
        y = np.random.default_rng(4).normal(size=(len(x), tr.N))
        a = tr.operator(x)
        b = np.column_stack(((a[:, :, None, :]*tr.design(x)[:, None, :, None]).reshape(len(x)*tr.N, -1),
                             a.reshape(-1, tr.N)))
        d2 = np.diff(np.eye(tr.N), n=2, axis=0)
        h = b.T@b*3.
        h[-tr.N:, -tr.N:] += .55*(np.eye(tr.N)+.22*d2.T@d2)
        h[:-tr.N, :-tr.N] += np.eye(tr.N*tr.B)
        z = np.linalg.solve(h, 3.*b.T@y.ravel())
        lhs, rhs = fit_tract.eliminate(x, y, harmonic=True)
        np.testing.assert_allclose(np.linalg.solve(lhs+np.eye(len(lhs)), rhs), z[:-tr.N], atol=1.e-12)

    def test_exact_mask_before_adaptation(self):
        rng = np.random.default_rng(257)
        vowels = np.arange(13)%tr.K
        notes = np.linspace(47., 78., len(vowels))
        y = rng.normal(size=(len(notes), tr.N))*.2
        for harmonic in (True, False):
            model = field(harmonic)
            data = model.collect(notes, vowels, y)
            full, missing = model.all_masks(data)
            np.testing.assert_allclose(full, model.solve(data), atol=1.e-12)
            for v in range(tr.K):
                keep = vowels != v
                subset = model.collect(notes[keep], vowels[keep], y[keep])
                independent = model.solve(subset)
                np.testing.assert_allclose(model.solve(data.hide(tr.VOWELS[v])), independent, atol=1.e-12)
                np.testing.assert_allclose(missing[v], independent[v], atol=1.e-12)
                changed = model.collect(np.where(keep, notes, 87.), vowels,
                                        np.where(keep[:, None], y, 1.))
                np.testing.assert_allclose(model.all_masks(changed)[1][v], independent[v], atol=1.e-12)

    def test_gain_order_sparse_and_file_round_trip(self):
        model = field()
        refs = references()
        x = model.prepare(refs)
        self.assertEqual(x.shape, (5, 32))
        np.testing.assert_array_equal(x, model.prepare(reversed(refs)))
        np.testing.assert_allclose(x, model.prepare([replace(r, envelope=r.envelope+3.) for r in refs]),
                                   atol=1.e-12)
        with self.assertRaises(ValueError):
            model.prepare(refs[:1]*2)
        self.assertTrue(np.isfinite(model.prepare(refs[:1])).all())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"field.json"
            model.save(path, {"input":"example"})
            other, proof = tr.Field.load(path)
            self.assertEqual(proof["input"], "example")
            np.testing.assert_allclose(model.predict([60, 63], [0, 4], x), other.predict([60, 63], [0, 4], x))
            with self.assertRaises(FileExistsError):
                model.save(path, {})

    def test_training_only_support(self):
        from experiments import aligned_cache
        row, _ = aligned_cache.process(piece())
        obs = list(fd.measurements(row))
        self.assertEqual(len(obs), 1)
        self.assertEqual(fd.group(obs).count.sum(), 1)
        with self.assertRaises(ValueError):
            fd.group(obs*2)
        with self.assertRaises(ValueError):
            list(fd.measurements(replace(row, split="valid")))
        with self.assertRaises(ValueError):
            fit_tract.contributions({"private":(), "nit":(), "pjs":()}, harmonic=True)

    def test_nominal_pitch_query_only(self):
        model = field()
        g = (len(fd.ds.ANCHORS), tr.K)
        values = np.zeros((*g, fd.ds.WIDTH))
        x = np.tile(np.asarray(fd.ds.ANCHORS)[:, None], (1, tr.K))
        live = np.zeros(g, int)
        live[[5, 7]] = 1
        source = fd.Grid("one", values, x, live)
        _, _, a = measure_tract.trials(model, (source, source))
        _, _, b = measure_tract.trials(model, (source, replace(source, pitch=x+1.)))
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_japanese_contrasts_have_zero_vowel_mean(self):
        model = field()
        g = (len(fd.ds.ANCHORS), tr.K)
        values = np.zeros((*g, fd.ds.WIDTH))
        x = np.tile(np.asarray(fd.ds.ANCHORS)[:, None], (1, tr.K))
        src = fd.Grid("nit", values, x, np.ones(g, int))
        delta = jp.contrast(model, (src, src))
        np.testing.assert_allclose(delta.mean(0), 0., atol=1.e-12)
        np.testing.assert_array_equal(jp.adjusted(model, delta, 0.).curve, model.curve)
        private = replace(src, name="acv001")
        with self.assertRaises(ValueError):
            jp.contrast(model, (private, private))
        with self.assertRaises(ValueError):
            probe_tract.recovery(model, {"male1":(src, src)}, {"male1":(src, src)})
