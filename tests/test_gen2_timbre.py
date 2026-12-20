"""Artificial spectra exercise the address, evidence and rendering contracts."""

import json
import unittest
from dataclasses import replace

import numpy as np
import torch

from utvocal.gen2 import bank, calibration, conditioning
from utvocal.gen2 import timbre as tc


def spectral(seed):
    rng = np.random.default_rng(seed)
    return tuple(tc.normalize(rng.normal(0.0, 0.1, tc.DIM)).tolist())


def take(key, note=60, *, clip=None, layer="middle", voice="A", cv="ra", context="-", effort=None):
    return bank.Take(
        str(key), clip or str(key), voice, cv, note, spectral(key), layer, context, effort
    )


class TestTimbre(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            self.field = tc.ColorField(24).eval()
        self.anchors = [
            take(0, 60),
            take(1, 60),
            take(2, 69, layer="upper"),
            take(3, 64, context="i"),
            take(4, 58, voice="B"),
            take(5, 64, cv="ri"),
        ]
        self.bank = bank.Bank(self.anchors)
        self.req = bank.Request("A", "ra", 69, context="-")

    def test_pin_target_and_layer_are_distinct(self):
        req = replace(self.req, uid="0")
        a = self.bank.resolve(req)
        self.assertEqual(a.ids, ("0",))
        self.assertEqual(a.match, "pinned")
        self.assertTrue(a.outside_register and a.unknown_effort and a.inferred_effort)
        for midi in (42, 60, 81):
            for effort in bank.EFFORT.values():
                ev = self.bank.resolve(replace(req, midi=midi, effort=effort))
                self.assertEqual(ev.ids, ("0",))
        x, _ = self.bank.predict(self.field, [replace(req, midi=60)])
        np.testing.assert_allclose(x[0], self.anchors[0].spectrum, atol=1.0e-6)
        with self.assertRaises(ValueError):
            self.bank.resolve(replace(req, layer="upper"))
        low = self.bank.resolve(replace(self.req, layer="middle"))
        self.assertEqual(low.ids, ("0", "1"))
        self.assertEqual(self.bank.resolve(replace(self.req, context="i")).ids, ("3",))
        self.assertEqual(self.bank.resolve(replace(self.req, syllable="sa")).match, "vowel")
        self.assertEqual(self.bank.resolve(replace(self.req, voice="B")).ids, ("4",))

    def test_wrong_voice_or_pin_never_falls_back(self):
        for args in (
            dict(uid="4"),
            dict(uid="5"),
            dict(uid="missing"),
            dict(voice="C"),
            dict(layer="bad"),
            dict(syllable="ro"),
        ):
            with self.assertRaises(ValueError):
                self.bank.resolve(replace(self.req, **args))
        with self.assertRaises(ValueError):
            bank.Bank([self.anchors[0]] * 2)

    def test_roundtrip_and_order(self):
        alt = bank.Bank(reversed(self.anchors))
        for v in (alt, bank.Bank.loads(self.bank.dumps())):
            self.assertEqual(self.bank.dumps(), v.dumps())
            self.assertEqual(self.bank.revision, v.revision)
            np.testing.assert_array_equal(
                self.bank.resolve(self.req).features, v.resolve(self.req).features
            )
        for wrong in ({}, {"format": bank.FORMAT, "takes": [{}]}, {"format": "bad", "takes": []}):
            with self.assertRaises(ValueError):
                bank.Bank.loads(json.dumps(wrong))

    def test_source_effort_is_only_evidence(self):
        a = bank.Bank([take(0, 45, effort=1.0), take(1, 75, effort=-1.0)])
        r = a.resolve(replace(self.req, layer="middle"))
        self.assertTrue(r.inferred_effort)
        self.assertFalse(r.unknown_effort)
        weak = a.resolve(replace(self.req, effort=-1.0))
        self.assertFalse(weak.inferred_effort)
        self.assertEqual(weak.ids, r.ids)
        self.assertEqual(bank.EFFORT, {"Low": -1.0, "Medium": 0.0, "High": 1.0})

    def test_many_segments_in_one_clip_get_one_vote(self):
        voice = bank.Bank([take(0), take(1), replace(take(0), uid="2")])
        other = bank.Bank([take(0), take(1)])
        np.testing.assert_allclose(
            voice.resolve(self.req).features, other.resolve(self.req).features, atol=1.0e-6
        )

    def test_interpolation_invariants_and_gradients(self):
        x = np.array([spectral(i) for i in range(4)])
        np.testing.assert_allclose(bank.mix(x, [1.0, 0.0, 0.0, 0.0]), x[0], atol=1.0e-6)
        q = bank.mix(x, [0.0, 2.0, 0.0, 3.0])
        self.assertAlmostEqual(float(np.exp(q[tc.BANDS] * 10.0).sum()), 1.0, places=5)
        self.assertAlmostEqual(float(q[tc.ENVELOPE].mean()), 0.0, places=6)
        for bad in ([0] * 4, [1, -1, 0, 1], [0, 1, np.nan, 1], [1, 1]):
            with self.assertRaises(ValueError):
                bank.mix(x, bad)
        e = self.bank.resolve(replace(self.req, midi=74, effort=1.0))
        output = self.field(torch.as_tensor(e.features))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(
            all(p.grad is not None and p.grad.isfinite().all() for p in self.field.parameters())
        )
        self.assertGreater(float(self.field.net[-1].weight.grad.abs().sum()), 0.0)

    def test_invalid_shapes_and_values(self):
        for bad in (
            dict(layer=""),
            dict(uid=" "),
            dict(voice=""),
            dict(midi=128),
            dict(effort=np.nan),
            dict(effort=2.0),
            dict(syllable="breath"),
        ):
            with self.assertRaises(ValueError):
                replace(self.req, **bad)
        for bad in ([0.0], [np.nan] * 48):
            with self.assertRaises(ValueError):
                tc.normalize(bad)
        with self.assertRaises(ValueError):
            tc.describe([60], [0], [spectral(0)], 0, [60], [0], votes=[0.0])
        with self.assertRaises(ValueError):
            self.bank.predict(self.field.train(), [self.req])

    def test_calibration_uses_only_supported_layers(self):
        rows = [take(k, 55 + 5 * (k % 3), layer=str(k % 3)) for k in range(15)]
        b = bank.Bank(rows)
        trust = calibration.calibrate(b, self.field, "A")
        self.assertEqual((trust.layers, trust.clips), (3, 15))
        self.assertTrue(all(0.0 <= x <= 1.0 for x in trust.gains))
        # A new effort request or a pin must bypass the register correction.
        disabled = replace(trust, gains=(0.0, 0.0, 0.0))
        requests = [self.req, replace(self.req, effort=-1.0), replace(self.req, uid="0")]
        adjusted, _ = calibration.predict(b, self.field, requests, disabled)
        raw, info = b.predict(self.field, requests)
        np.testing.assert_allclose(adjusted[0], tc.normalize(info[0].features[:48]), atol=1.0e-6)
        np.testing.assert_array_equal(adjusted[1:], raw[1:])
        with self.assertRaises(ValueError):
            calibration.predict(bank.Bank(rows[1:]), self.field, requests, disabled)
        same_clip = bank.Bank([replace(r, clip="one") for r in rows])
        trust = calibration.calibrate(same_clip, self.field, "A", min_clips=1)
        self.assertEqual(trust.clips, 0)
        self.assertEqual(trust.gains, (1.0, 1.0, 1.0))

    def test_condition_only_vowel_in_selected_note(self):
        rng = np.random.default_rng(71)
        original = tc.normalize(rng.normal(0.0, 0.1, (70, tc.DIM)))
        index = np.repeat(np.arange(2), 35)
        use = np.ones(70, bool)
        use[:10] = False
        use[18:21] = False
        goals = np.stack([spectral(1), spectral(2)])
        result = conditioning.condition(original, index, use, goals, amount=[1.0, 0.0])
        exclude = ~use | (index == 1)
        exclude[[10, 34]] = True
        np.testing.assert_array_equal(result[exclude], original[exclude])
        self.assertGreater(abs(result - original).max(), 0.03)
        np.testing.assert_allclose(np.exp(result[:, tc.BANDS] * 10.0).sum(1), 1.0, atol=1.0e-5)
        np.testing.assert_allclose(result[:, tc.ENVELOPE].mean(1), 0.0, atol=1.0e-5)
        # Relative differences in the interior survive the change of identity.
        np.testing.assert_allclose(
            np.diff(original[22:26, :32], axis=0), np.diff(result[22:26, :32], axis=0), atol=2.0e-6
        )
        for mask in (np.zeros(70, bool), np.arange(70) < 3):
            np.testing.assert_array_equal(
                conditioning.condition(original, index, mask, goals), original
            )
        for bad in (index[::-1], index - 1, index + 1):
            with self.assertRaises(ValueError):
                conditioning.condition(original, bad, use, goals)


if __name__ == "__main__":
    unittest.main()
