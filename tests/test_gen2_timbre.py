"""Artificial spectra exercise the address, evidence and rendering contracts."""

import json
import unittest
from dataclasses import replace

import numpy as np
import torch

from utvocal.gen2 import bank, calibration, conditioning, session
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

    def test_sustain_pools_only_the_requested_voice_and_vowel(self):
        source = bank.Bank([*self.anchors, take(6, 71, cv="ka")])
        voice = session.Voice(source, self.field, "A")
        onset, body, trace = voice.layers([self.req])
        self.assertEqual(trace[0].ids, ("0", "1", "2"))
        self.assertEqual(trace[0].nucleus_ids, ("0", "1", "2", "3", "6"))
        self.assertGreater(abs(onset - body).max(), 0.001)
        whole = source.resolve(self.req, whole_vowel=True)
        np.testing.assert_allclose(body[0], tc.normalize(whole.features[: tc.DIM]), atol=1.0e-6)
        for req in (replace(self.req, uid="0"), replace(self.req, layer="upper")):
            a, b, rows = voice.layers([req])
            np.testing.assert_array_equal(a, b)
            self.assertFalse(rows[0].nucleus_ids)
            self.assertEqual(source.resolve(req, whole_vowel=True).ids, rows[0].ids)
        # A real effort annotation must not be averaged as unknown evidence.
        marked = bank.Bank([*self.anchors, take(7, 69, effort=1.0, cv="ka")])
        known = session.Voice(marked, self.field, "A")
        a, b, rows = known.layers([self.req])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, known.predict([self.req])[0])

    def test_layered_effort_uses_only_the_predicted_change(self):
        voice = session.Voice(self.bank, self.field, "A")
        requests = [self.req, replace(self.req, effort=-1.0), replace(self.req, effort=1.0)]
        attack, body, trace = voice.layers(requests)
        direct, _ = voice.predict(requests)
        for lane in (attack, body):
            np.testing.assert_allclose(
                lane[:, :32] - lane[0, :32], direct[:, :32] - direct[0, :32], atol=1.0e-6
            )
        self.assertTrue(all(q.unknown_effort and q.inferred_effort for q in trace))

    def test_onset_transition_never_modifies_late_vowels_or_rests(self):
        x = tc.normalize(np.zeros((80, tc.DIM)))
        target = np.stack([spectral(1), spectral(2)])
        onset = np.stack([spectral(3), spectral(4)])
        note = np.repeat([0, 1], 40)
        active = np.ones(80, bool)
        active[:5] = False
        y = conditioning.condition(x, note, active, target)
        z = conditioning.condition(x, note, active, target, attacks=onset, transition=12)
        changed = np.flatnonzero((z != y).any(1))
        self.assertEqual(set(changed), set(range(6, 17)) | set(range(41, 52)))
        np.testing.assert_array_equal(z[:5], x[:5])
        for args in (dict(attacks=onset[:1]), dict(transition=0)):
            with self.assertRaises(ValueError):
                conditioning.condition(x, note, active, target, **args)

    def test_detail_amount_matches_two_pass_spectral_fusion(self):
        rng = np.random.default_rng(128)
        x = tc.normalize(rng.normal(size=(100, tc.DIM)))
        index = np.repeat(np.arange(4), 25)
        region = np.arange(100) % 25 >= 3
        target, head = rng.normal(size=(2, 4, tc.DIM))

        def run(**options):
            return conditioning.condition(x, index, region, target, attacks=head, **options)

        left = [0.0, 0.65, 0.77, 0.0]
        right = [1.0, 1.0, 0.0, 0.0]
        both = run(amount=left, detail_amount=right)
        np.testing.assert_array_equal(both[:, tc.ENVELOPE], run(amount=left)[:, tc.ENVELOPE])
        np.testing.assert_array_equal(both[:, 32:], run(amount=right)[:, 32:])
        np.testing.assert_array_equal(both[index == 3], x[index == 3])
        np.testing.assert_array_equal(both[~region], x[~region])
        np.testing.assert_array_equal(run(amount=0.65), run(amount=0.65, detail_amount=0.65))
        self.assertGreater(np.max(abs(both[index == 0, 32:] - x[index == 0, 32:])), 0.1)

    def test_zero_amount_preserves_raw_channels_and_rejects_bad_detail(self):
        x = np.random.default_rng(11).normal(size=(21, tc.DIM))
        index = np.zeros(21, int)
        region = np.ones(21, bool)
        target = np.zeros((1, tc.DIM))

        def run(**kw):
            return conditioning.condition(x, index, region, target, **kw)

        np.testing.assert_array_equal(run(amount=0.0, detail_amount=0.9)[:, :32], x[:, :32])
        np.testing.assert_array_equal(run(amount=0.9, detail_amount=0.0)[:, 32:], x[:, 32:])
        for value in (True, 1.1, -0.1, "1", float("nan"), [0.1, 0.2], [[0.8]]):
            with self.assertRaises(ValueError):
                run(amount=0.0, detail_amount=value)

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
