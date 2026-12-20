import unittest

import numpy as np

from utvocal.gen2 import bank, timbre
from utvocal.gen2 import consonants as cs


def spec(x):
    v = np.zeros(timbre.DIM)
    v[0] = x
    v[33] = x * 0.5
    v[-3:] = 0.2
    return timbre.normalize(v)


def take(uid, cv="sa", clip=None, voice="A", layer="low", context="-"):
    return bank.Take(uid, clip or uid, voice, cv, 60.0, spec(0.5).tolist(), layer, context)


class ConsonantTests(unittest.TestCase):
    def setUp(self):
        rows = [
            take("one", clip="p"),
            take("alias", clip="p", context="o"),
            take("two", context="i"),
            take("three", "su", layer="high"),
            take("missing", "so"),
            take("other", "si", voice="B"),
            take("vowel", "a"),
            take("stop", "ta"),
            take("voiced", "ra"),
        ]
        self.voice = bank.Bank(rows)
        self.library = cs.Consonants(
            self.voice,
            {
                "one": spec(0.2),
                "alias": spec(0.2),
                "two": spec(0.6),
                "three": spec(-0.2),
                "other": spec(0.45),
                "stop": spec(0.65),
            },
        )

    def test_same_file_counts_once_and_context_wins(self):
        row = self.library.choose(bank.Request("A", "sa", 60.0))
        self.assertEqual(row.ids, ("alias", "one", "two"))
        self.assertEqual(row.match, "syllable")
        x = timbre.normalize((spec(0.2) + spec(0.6)) * 0.5)
        np.testing.assert_allclose(row.spectrum, x, atol=1.0e-7)
        same = self.library.choose(bank.Request("A", "sa", 75.0, context="i"))
        self.assertEqual((same.ids, same.match), (("two",), "context"))

    def test_no_vowel_other_voice_or_wrong_layer_fallback(self):
        for req in [
            bank.Request("A", "a", 60.0),
            bank.Request("A", "ra", 60.0),
            bank.Request("A", "ka", 60.0),
            bank.Request("B", "ta", 60.0),
            bank.Request("A", "ta", 60.0, layer="high"),
        ]:
            self.assertIsNone(self.library.choose(req))
        z = self.library.choose(bank.Request("A", "sa", 60.0, layer="high"))
        self.assertEqual((z.match, z.ids), ("initial", ("three",)))

    def test_pin_is_binding_even_when_noise_is_missing(self):
        self.assertIsNone(self.library.choose(bank.Request("A", "so", 64.0, uid="missing")))
        p = self.library.choose(bank.Request("A", "sa", 72.0, uid="two"))
        self.assertEqual(p.match, "pinned")
        np.testing.assert_allclose(p.spectrum, spec(0.6), atol=1.0e-7)
        for req in [
            bank.Request("B", "sa", 64.0, uid="one"),
            bank.Request("A", "su", 64.0, uid="one"),
            bank.Request("A", "sa", 60.0, uid="one", layer="high"),
        ]:
            with self.assertRaises(ValueError):
                self.library.choose(req)

    def test_blend_does_not_invent_missing_sources(self):
        a = self.library.choose(bank.Request("A", "sa", 60.0))
        b = self.library.choose(bank.Request("B", "si", 60.0))
        self.assertEqual(cs.blend([None, b], [1.0, 0.0]), (None, 0.0))
        pick, w = cs.blend([None, b], [0.25, 0.75])
        self.assertIs(pick, b)
        self.assertAlmostEqual(w, 0.75)
        pick, w = cs.blend([a, None, b], [0.3, 0.2, 0.5])
        self.assertEqual(pick.match, "blend")
        self.assertAlmostEqual(w, 0.8)
        np.testing.assert_allclose(
            pick.spectrum, bank.mix(np.stack([a.spectrum, b.spectrum]), [0.3, 0.5]), atol=1.0e-7
        )

    def test_only_tagged_frames_and_no_timing_side_effect(self):
        a = self.library.choose(bank.Request("A", "sa", 60.0))
        j = np.repeat([0, 1, 2], 14)
        x = np.tile(spec(0.04), (len(j), 1))
        on = np.arange(len(j)) % 14 < 7
        on[4] = False
        y = cs.apply(x, j, on, [a, None, a], amount=[1.0, 1.0, 0.0])
        use = np.any(x != y, axis=1)
        np.testing.assert_array_equal(np.flatnonzero(use), [1, 2, 3, 5])
        np.testing.assert_allclose(y[2], a.spectrum, atol=1.0e-7)
        np.testing.assert_allclose(np.exp(10.0 * y[:, timbre.BANDS]).sum(1), 1.0, atol=1.0e-6)
        np.testing.assert_array_equal(x, np.tile(spec(0.04), (len(j), 1)))

    def test_bad_spectrum_and_bad_choices_fail_closed(self):
        for desc in [
            {"vowel": spec(0.0)},
            {"voiced": spec(0.0)},
            {"x": spec(0.4)},
            {"one": np.zeros((1, timbre.DIM))},
            {"one": np.full(timbre.DIM, np.nan)},
        ]:
            with self.assertRaises(ValueError):
                cs.Consonants(self.voice, desc)
        for shares in [[0.5, 0.7], [0.0, -1.0], [np.nan, 0.0]]:
            with self.assertRaises(ValueError):
                cs.blend([None, None], shares)
        with self.assertRaises(ValueError):
            cs.apply(np.zeros((3, 48)), [0, 0, 0], [True] * 3, [None], amount=np.nan)
