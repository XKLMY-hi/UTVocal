from dataclasses import replace
import unittest

import numpy as np

from experiments import exact_octave as eo, restore_grid as rg
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.joint import tract as tr


class MissingPartialTests(unittest.TestCase):
    def test_frames_and_measured_grid(self):
        t = np.arange(64*HOP)/SR
        signal = (.2*np.sin(2*np.pi*202*t)+.1*np.cos(2*np.pi*404*t)).astype(np.float32)
        p = ac.analyze(signal, version=ac.REFINED)
        x = eo.samples(signal, 0, 64)
        np.testing.assert_array_equal(x[:16], eo.samples(signal, 0, 16))
        np.testing.assert_array_equal(x[-16:], eo.samples(signal, 48, 16))
        np.testing.assert_array_equal(x[3:19], eo.samples(signal, 3, 16))
        result = eo.observe(x, p)
        good = p[:, ac.STRENGTH] == 1.
        self.assertGreater(good.sum(), 40)
        np.testing.assert_allclose(result["full"][good], tr.zero_gain(p[good, ac.ENV]), atol=5.e-5)
        with self.assertRaises(ValueError):
            eo.samples(signal, 56, 16)

    def test_grid_discards_all_and_only_odd_partials(self):
        rng = np.random.default_rng(123)
        x = rng.normal(0., .15, (8, eo.COUNT))
        hz = np.linspace(100., 480., len(x))
        reduced = eo.envelope(x[:, eo.EVEN], hz*2.)
        filled = x.copy()
        filled[:, 0] = x[:, 1]
        filled[:, 2:-1:2] = .5*(x[:, 1:-2:2]+x[:, 3::2])
        np.testing.assert_allclose(reduced, eo.envelope(filled, hz), atol=1.e-12)
        altered = x.copy()
        altered[:, eo.ODD] *= -3.
        np.testing.assert_array_equal(reduced, eo.envelope(altered[:, eo.EVEN], hz*2.))
        self.assertGreater(np.max(abs(eo.envelope(altered, hz)-eo.envelope(x, hz))), .1)
        with self.assertRaises(ValueError):
            eo.envelope(x[:, :3], hz)

    def test_restore_features_never_see_hidden_partials(self):
        rng = np.random.default_rng(1)
        m = 20
        z = rng.normal(size=(m, tr.N))
        h = rng.normal(size=(m, 12))
        rows = [dict(note=61., group=60, vowel=tr.VOWELS[i%5], singer="held") for i in range(m)]
        panel = rg.Panel(rows, dict(full=z, even=z*.75, lines=h), "valid")
        def encode(p, mode):
            return rg.basis(*p.observations("even"), p.vowels, mode)
        other = h.copy()
        other[:, ::2] = 100.
        alternative = replace(panel, data=panel.data | dict(lines=other, full=z*3.))
        for mode in rg.MODES:
            np.testing.assert_array_equal(encode(panel, mode), encode(alternative, mode))
            with self.assertRaises(ValueError):
                rg.assemble(panel, mode)
        wrong = replace(panel, rows=[dict(r, vowel="i") for r in rows])
        np.testing.assert_array_equal(encode(panel, "blind"), encode(wrong, "blind"))
        self.assertFalse(np.array_equal(encode(panel, "labeled"), encode(wrong, "labeled")))
        env, lines, notes = panel.observations("upper")
        np.testing.assert_array_equal(notes, np.full(m, 49.))
        np.testing.assert_allclose(lines, tr.zero_gain(h[:, :6]))
        np.testing.assert_array_equal(env, z)

    def test_cells_never_share_audio(self):
        rows = [dict(singer="v", group=k, task=t, vowel=v, source=f"{t}-{v}")
                for t, k in (("arpeggios", 60), ("scales", 60), ("arpeggios", 72)) for v in tr.VOWELS]
        p = rg.Panel(rows, {}, "valid")
        self.assertEqual(len(list(rg.cells(p))), 1)
        self.assertFalse(list(rg.cells(replace(p, rows=rows[:-1]))))
        rows[5]["source"] = rows[0]["source"]
        with self.assertRaises(ValueError):
            list(rg.cells(p))
