import unittest

import numpy as np

from utvocal.gen2 import timbre, voiceprint as vp, vowel_completion


class MissingContrast(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9308)
        self.encoder = vp.Encoder(rng.normal(0, 0.03, vp.SHAPE))
        self.voice = vp.Voiceprint(self.encoder.prior_id, rng.normal(0, 0.08, vp.SHAPE))
        self.tables = rng.normal(0, 7, (2, 5, 42))
        self.v = np.array([0, 1, 0, 3, 3])
        self.pitch = np.array([52.0, 71.0, 64.0, 57.0, 66.0])
        self.effort = np.array([-0.2, 0.0, 0.2, -0.6, 0.6])
        self.y = timbre.normalize(rng.normal(0, 0.07, (5, 48)))
        self.names = np.array(["a", "b", "c", "a", "d"])

    def apply(self, *, index=None, vowels=None, voice=None, **options):
        args = (
            self.v if vowels is None else vowels,
            self.pitch,
            self.effort,
            self.y,
            self.names,
        )
        if index is not None:
            args = tuple(a[index] for a in args)
        options.setdefault("anchors", self.tables)
        return vowel_completion.complete(
            self.encoder, self.voice if voice is None else voice, *args, **options
        )

    def test_mask_is_exact_at_every_effort_and_pitch(self):
        original = self.voice.dumps()
        result = self.apply()
        self.assertEqual(len(result.dumps()), vp.SIZE)
        self.assertEqual(original, self.voice.dumps())
        self.assertEqual(result.dumps(), vp.Voiceprint.loads(result.dumps()).dumps())
        diff = result.coefficients - self.voice.coefficients
        np.testing.assert_array_equal(diff[5:], 0)
        np.testing.assert_array_equal(diff[:, 42:], 0)
        for f in (26, 49, 72, 93):
            for e in (-1, 0, 1):
                delta = vp.basis(np.arange(5), f, e) @ diff
                np.testing.assert_allclose(delta[[0, 1, 3]], 0, atol=1e-7)
                self.assertTrue((np.abs(delta[[2, 4]]).max(-1) > 0.01).all())
                np.testing.assert_allclose(delta[:, :32].mean(1), 0, atol=1e-7)
                np.testing.assert_allclose(delta[:, 32:42].mean(1), 0, atol=1e-7)

    def test_noop_and_interpolation(self):
        self.assertIs(self.apply(amount=0), self.voice)
        self.assertIs(self.apply(vowels=np.arange(5)), self.voice)
        self.assertIs(self.apply(vowels=np.ones(5, int)), self.voice)
        full = self.apply()
        half = self.apply(amount=0.5)
        np.testing.assert_allclose(
            half.coefficients,
            (full.coefficients + self.voice.coefficients) / 2,
            atol=1e-7,
        )

    def test_one_vote_per_recording_and_invariant_to_group_order(self):
        res = self.apply()
        for x in (
            self.apply(index=[2, 0, 1, 4, 3]),
            self.apply(index=[0, 0, 0, 1, 2, 3, 4]),
            self.apply(anchors=self.tables[::-1]),
        ):
            np.testing.assert_allclose(res.coefficients, x.coefficients, atol=1e-7)

    def test_invalid_parameters_fail_even_for_full_evidence(self):
        for opts in (
            dict(anchors=self.tables[0]),
            dict(anchors=np.full_like(self.tables, np.nan)),
            dict(anchors=self.tables.astype(str)),
            dict(anchors=self.tables * 100),
            dict(amount=-0.1),
            dict(amount=True),
            dict(amount=np.inf),
            dict(voice=vp.Voiceprint(bytes(32), self.voice.coefficients)),
        ):
            with self.assertRaises(ValueError):
                self.apply(vowels=np.arange(5), **opts)
        with self.assertRaises(ValueError):
            self.apply(vowels=[0, 1, 2, 3, 5])
