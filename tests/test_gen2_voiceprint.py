import unittest
from types import SimpleNamespace

import numpy as np
import torch

from utvocal.gen2 import articulation_color as ac
from utvocal.gen2 import bank, retake, singing, timbre, voiceprint as vp


def source(uid, vowel, n, pitch, *, voice="A", layer=None, context=None, initial=""):
    a = np.zeros(timbre.DIM)
    a[n] = 0.45
    a[44:] = 0.15
    return bank.Take(
        uid,
        "private-recording-" + uid,
        voice,
        initial + vowel,
        pitch,
        tuple(a.tolist()),
        layer=layer,
        context=context,
    )


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.encoder = vp.Encoder(np.zeros(vp.SHAPE))
        self.takes = [
            source("take0", "a", 0, 56, layer="L", initial="s", context="a"),
            source("take1", "i", 1, 62, initial="sh", context="i"),
            source("take2", "a", 2, 73, layer="H", context="e"),
            source("take3", "o", 3, 66, voice="B"),
        ]
        self.library = bank.Bank(self.takes)
        self.prior = np.zeros((ac.N, 48))
        self.a = self.encoder.enroll(self.library, "A")
        self.b = self.encoder.enroll(self.library, "B")

    def test_fixed_size_and_round_trip(self):
        few = ac.Color.plain(self.b)
        full = ac.compile_color(self.encoder, self.library, "A", self.prior)
        for c in (few, full):
            blob = c.dumps()
            self.assertEqual(len(blob), ac.SIZE)
            self.assertNotIn(b"private-recording", blob)
            self.assertNotIn(b"take0", blob)
            self.assertEqual(ac.Color.loads(blob).dumps(), blob)
            for bad in (
                blob[:-1],
                blob + b"x",
                blob[:8] + bytes([blob[8] ^ 1]) + blob[9:],
            ):
                with self.assertRaises(ValueError):
                    ac.Color.loads(bad)
            with self.assertRaises(ValueError):
                c.voice.coefficients[0, 0] = 3.0
        with self.assertRaises(ValueError):
            vp.Encoder(np.ones(vp.SHAPE)).stack([self.b])

    def test_clip_equal_weight_and_group_isolation(self):
        from dataclasses import replace

        aliases = [replace(self.takes[0], uid="alias" + str(i)) for i in range(7)]
        solo = bank.Bank([*self.takes[:3], *aliases][::-1])
        np.testing.assert_allclose(
            self.encoder.enroll(solo, "A").coefficients,
            self.a.coefficients,
            atol=1.0e-6,
        )
        self.assertFalse(np.array_equal(self.a.coefficients, self.b.coefficients))
        with self.assertRaises(ValueError):
            self.encoder.enroll(solo, "B")

    def test_manual_overrides_compile_before_synthesis(self):
        code = self.encoder.enroll(self.library, "A", layer="L")
        exact = self.encoder.enroll(self.library, "A", pin="take0", syllable="sa")
        self.assertEqual(code.dumps(), exact.dumps())
        for keys in (
            dict(pin="take0"),
            dict(pin="take3", syllable="o"),
            dict(pin="take0", syllable="a"),
            dict(layer="unknown"),
        ):
            with self.assertRaises(ValueError):
                self.encoder.enroll(self.library, "A", **keys)

    def test_utterance_and_vowel_independent_size(self):
        refs = self.encoder.stack([self.a, self.b])
        self.assertEqual(refs.shape, (2, *vp.SHAPE))
        keys = np.linspace(24, 100, 2049)
        x = vp.basis(np.full(len(keys), 4), keys, 0)
        y = x @ refs[0]
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(np.abs(np.diff(y, axis=0)).max(), 0.02)
        self.assertGreater(np.ptp(y[:, 0]), 0.02)
        self.assertEqual(vp.basis(5, 60, 0).shape, (vp.ROWS,))
        for args in (
            (1, -1, 0),
            (0, 128, 0),
            (0, 60, np.nan),
            (6, 50, 0),
            (1.5, 63, 0),
        ):
            with self.assertRaises(ValueError):
                vp.basis(*args)

    def test_oto_articulation_scope(self):
        tone = ac.compile_color(
            self.encoder,
            self.library,
            "A",
            self.prior,
            attacks={"take0": self.takes[0].spectrum},
        )
        self.assertTrue(tone.articulation[: ac.N].any())
        self.assertTrue(tone.articulation[ac.N :].any())
        notes = np.array([0, 0, 0, 1, 1, 1])
        onset = np.array([1, 0, 0, 1, 0, 0], bool)
        active = np.array([1, 1, 1, 1, 1, 0], bool)
        h = ac.factors(
            ["s", "k"],
            ["a", "i"],
            notes,
            onset,
            active,
            np.array([-0.03, 0, 0.12, -0.04, 0.04, 0.19]),
        )
        self.assertTrue((h[onset, ac.N :] == 0).all())
        self.assertTrue((h[~onset, : ac.N] == 0).all())
        self.assertTrue((h[[2, 5]] == 0).all())
        self.assertTrue((h @ tone.articulation)[0].any())
        self.assertFalse((h @ tone.articulation)[3].any())

    def test_model_timbre_control_without_bank(self):
        torch.manual_seed(7)
        model = singing.SingingModel(6, self.encoder.prior, width=8).eval()
        x = torch.zeros(1, 12, 6)
        x[..., 0], x[..., -1] = 1.0, 1.0
        z = (
            torch.tensor(vp.basis(3, 64, 0), dtype=torch.float32)
            .view(1, 1, -1)
            .expand(1, 12, -1)
        )
        codes = torch.tensor(self.encoder.stack([self.a, self.b]))[None]
        w = torch.tensor([[[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6])
        a, b = [model(x, z, codes[:, i]) for i in range(2)]
        y = model(x, z, codes, w)
        self.assertTrue(torch.equal(a[:, :, :2], b[:, :, :2]))
        self.assertGreater((a[:, :, 2:34] - b[:, :, 2:34]).abs().max().item(), 0.1)
        torch.testing.assert_close(y[:, :6], a[:, :6])
        torch.testing.assert_close(y[:, 6:], b[:, 6:])
        blend = model(x, z, codes, torch.ones_like(w) * 0.5)
        torch.testing.assert_close(
            blend[:, :, 2:34], 0.5 * (a[:, :, 2:34] + b[:, :, 2:34])
        )
        hand = torch.zeros(1, 12, ac.ROWS)
        hand[:, 2, 0] = 0.5
        params = torch.zeros(1, 2, *ac.SHAPE)
        params[:, 0, 0, 0] = 0.35
        changed = model(x, z, codes, w, articulation=(hand, params))
        self.assertTrue(torch.equal(y[:, 3:], changed[:, 3:]))
        self.assertGreater((changed - y).abs().max().item(), 0.1)
        self.assertTrue(torch.equal(y[:, :, :2], changed[:, :, :2]))
        y.sum().backward()
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
            )
        )

    def test_locked_pitch_and_partial_retake(self):
        notes = [
            SimpleNamespace(start=0, end=4800),
            SimpleNamespace(start=4800, end=14400),
        ]
        mask = retake.select(notes, 480, 62, [retake.Region(1, 0.25, 0.75)])
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(32, 52))
        locked = np.zeros(62, bool)
        locked[43] = True
        old = np.arange(62, dtype="f")
        new = old + 80.0
        result = retake.merge(old, new, mask, locked=locked, fade=3)
        np.testing.assert_array_equal(old[~mask | locked], result[~mask | locked])
        self.assertEqual(result[38], new[38])
        self.assertLess(result[32], new[32])
        with self.assertRaises(ValueError):
            retake.select(notes, 480, 62, [retake.Region(2)])
        with self.assertRaises(ValueError):
            retake.merge(old, new[1:], mask)
        with self.assertRaises(ValueError):
            retake.Region(0, 0.51, 0.50)


if __name__ == "__main__":
    unittest.main()
