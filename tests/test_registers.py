import dataclasses
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from utvocal import acoustic, analysis_v2 as ac, articulation, performance, registers, vowel_profile as vp
from utvocal.score import Note, Score, score_key


MODELS = ("a"*64, "b"*64)


def fixture():
    def profile(h, offset):
        shifts = np.zeros((len(articulation.NUCLEI), len(ac.KNOTS)))
        shifts[:, 2] = offset
        return vp.Profile(MODELS, (("a", h*64),), 1., 1., shifts)
    return registers.Registers.ordered([(72., profile("e", -.33)), (60., profile("c", -.09))])


def prepared(midi=66):
    s = Score((Note("あ", midi, 0, 24000),), 24000)
    plan = acoustic.design(articulation.from_score(s), [[0, 0]], s.samples)
    p = np.zeros((len(plan.pitch), ac.CHANNELS), dtype=np.float32)
    p[:, ac.ACTIVE] = 1.
    p[:, ac.PITCH] = plan.pitch
    p[:, ac.STRENGTH] = .95
    return s, performance.Prediction(score_key(s), plan, p, np.array([[0, s.samples]]), np.array([0]))


class RegisterTests(unittest.TestCase):
    def test_held_out_register_and_vowel_are_both_masked(self):
        from experiments.register_holdout_score import split
        p, q = fixture().profiles
        layers = {(0, 0, "u"):(60., p), (0, 2, "u"):(72., q),
                  (0, 1, None):(66., dataclasses.replace(q, sources=(("a", "d"*64),)))}
        result = split(layers, 0, 1, "u", (2, 0))
        self.assertEqual(result.centers, (60., 72.))
        with self.assertRaisesRegex(ValueError, "pitch"):
            split(layers, 0, 1, "u", (0, 1, 2))
        with self.assertRaisesRegex(ValueError, "pitch"):
            split(layers, 0, 1, "u", (0, 2, 2))
        for v, digest in (("u", "f"*64), ("a", "d"*64)):
            layers[0, 2, "u"] = (72., dataclasses.replace(q, sources=((v, digest),)))
            with self.assertRaisesRegex(ValueError, "vowel or recording"):
                split(layers, 0, 1, "u", (0, 2))

    def test_bounded_mixture_and_exact_keys(self):
        x = [45, 55, 70]
        t = np.array([1., 45., 49., 55., 67., 70., 90.])
        w = registers.weights(x, t)
        np.testing.assert_allclose(w, [[1., 0., 0.], [1., 0., 0.], [.6, .4, 0.],
                                       [0., 1., 0.], [0., .2, .8], [0., 0., 1.], [0., 0., 1.]])
        for method in ("mean", "nearest", "linear", "smooth"):
            u = registers.weights(x, t, method)
            np.testing.assert_allclose(u.sum(-1), 1.)
            self.assertTrue((u >= 0.).all())
            np.testing.assert_allclose(registers.weights(x, 49., method), u[2])
        for centers, notes in (([60], [60]), ([0, 128], t), ([61, 60], t), ([60, 60], t),
                               (x, []), (x, [np.nan]), (x, [-1])):
            with self.assertRaises(ValueError):
                registers.weights(centers, notes)

    def test_rejects_overlapping_or_incompatible_support(self):
        p, q = fixture().profiles
        with self.assertRaisesRegex(ValueError, "recording"):
            registers.Registers((60., 70.), (p, p))
        with self.assertRaisesRegex(ValueError, "compatible"):
            other = dataclasses.replace(q, models=MODELS[::-1])
            registers.Registers((60., 70.), (p, other))
        with self.assertRaises(ValueError):
            registers.Registers((60., 60.), (p, q))

    def test_score_register_is_independent_of_manual_edits(self):
        bank = fixture()
        voice = SimpleNamespace(models=MODELS)
        for midi, level in [(45, -.09), (60, -.09), (66, -.21), (72, -.33), (81, -.33)]:
            score, pred = prepared(midi)
            before = pred.controls.copy()
            result = bank.apply(voice, pred, score).controls
            np.testing.assert_allclose(result[8:-8, ac.ENV.start+2], level, atol=1.e-6)
            if midi in bank.centers:
                direct = bank.profiles[bank.centers.index(midi)].apply(voice, pred)
                np.testing.assert_array_equal(result, direct.controls)
            manual = pred.with_pitch(pred.plan.pitch-1200)
            edited = bank.apply(voice, manual, score).controls
            np.testing.assert_array_equal(before, pred.controls)
            np.testing.assert_array_equal(result[:, ac.ENV], edited[:, ac.ENV])
            np.testing.assert_array_equal(manual.controls[:, ac.PITCH], edited[:, ac.PITCH])
            with self.assertRaisesRegex(ValueError, "Score"):
                bank.apply(voice, pred, prepared(midi+1)[0])

    def test_roundtrip_and_legacy_layer(self):
        voice = SimpleNamespace(models=MODELS)
        score, pred = prepared()
        bank = fixture()
        with tempfile.TemporaryDirectory() as folder:
            for i, profile in enumerate((bank, bank.profiles[0])):
                path = Path(folder)/f"voice{i}.json"
                profile.save(path)
                with self.assertRaises(FileExistsError):
                    profile.save(path)
                instance = registers.load(path)
                np.testing.assert_array_equal(registers.adapt(instance, voice, pred, score).controls,
                                              registers.adapt(profile, voice, pred, score).controls)
            for text in ("[]", "{}", json.dumps(dict(format=registers.FORMAT, layers=[], centers=[40, 80]))):
                path.write_text(text, encoding="utf8")
                with self.assertRaises(ValueError):
                    registers.load(path)
