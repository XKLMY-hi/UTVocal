"""Independent notation, optional example, and voice-selection lanes."""

import unittest
from dataclasses import replace

import numpy as np
import torch

from utvocal.gen2 import (
    bank,
    completion,
    diction,
    effort,
    performer,
    session,
    style,
    timbre,
)


class TestSession(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            self.gate = style.Sustain().eval()
            self.color = timbre.ColorField().eval()
            self.axis = effort.Response().eval()
            self.expert = session.Expert(
                performer.Planner().eval(), diction.Diction().eval(), self.gate
            )
        self.score = [
            diction.Syllable(0, 48000, 62, "r", "a"),
            diction.Syllable(48000, 96000, 65, "", "i"),
        ]
        x = timbre.normalize(np.linspace(-0.3, 0.3, timbre.DIM))
        a = bank.Take("1", "clip", "voice", "ra", 62, tuple(x.tolist()))
        self.bank = bank.Bank([a])
        self.req = bank.Request("voice", "ra", 62, uid="1")

    def test_paired_axis_and_programmatic_edits(self):
        v = session.Voice(self.bank, self.color, "voice", self.axis)
        choices = [replace(self.req, effort=f) for f in (-1.0, 0.0, 1.0)]
        y, ev = v.predict(choices)
        self.assertTrue(all(r.match == "pinned" and r.unknown_effort for r in ev))
        np.testing.assert_allclose(y[1], self.bank.takes["1"].spectrum, atol=1.0e-6)
        np.testing.assert_allclose(y[1, :32], 0.5 * (y[0, :32] + y[2, :32]), atol=1.0e-6)
        np.testing.assert_allclose(np.exp(10.0 * y[:, 32:44]).sum(1), 1.0, atol=1.0e-5)
        with self.assertRaises(ValueError):
            effort.shift(self.axis, np.stack([ev[1].features]), y[1:2], 1.0, 0.0)
        with self.assertRaises(ValueError):
            session.interpolate(y, y, 1.2)
        mixed = session.interpolate(y, y[::-1], [0.0, 0.5, 1.0])
        np.testing.assert_allclose(mixed[0], mixed[-1], atol=1.0e-6)

    def test_score_id_ignores_voice_and_rejects_stale_intent(self):
        p = self.expert.propose(self.score, 96000)
        same = self.expert.propose(self.score, 96000, density=0.0)
        self.assertEqual(p.score_id, same.score_id)
        other = [replace(self.score[0], initial="k"), self.score[1]]
        self.assertNotEqual(self.expert.propose(other, 96000).score_id, p.score_id)
        mask = p.performance.active.copy()
        edited = p.edited(np.full(len(mask), -70.0), mask)
        self.assertEqual(edited.score_id, p.score_id)
        self.assertTrue((edited.performance.pitch[mask] == -70.0).all())
        self.assertFalse(np.array_equal(p.performance.pitch, edited.performance.pitch))
        np.testing.assert_array_equal(edited.marks, p.marks)
        self.assertEqual(len(edited.performance.pitch), (96000 + p.lead + 239) // 240)

    def test_timing_edits_recompute_lead_and_preserve_unspecified_marks(self):
        notes = self.score
        old = self.expert.propose(notes, 96000)
        new = self.expert.propose(
            notes, 96000, timing_edits=[dict(note=0, width_ms=100.0, landing_ms=-15.0)]
        )
        self.assertEqual(new.score_id, old.score_id)
        self.assertEqual(new.lead, 5520)
        self.assertEqual(len(new.performance.pitch), (96000 + 5520 + 239) // 240)
        np.testing.assert_array_equal(new.marks[0], [-5520, -720])
        np.testing.assert_array_equal(new.marks[1], old.marks[1])
        changed = session.retime(
            notes, new.marks, [dict(note=0, landing_ms=20.0), dict(note=1, landing_ms=-10.0)]
        )
        np.testing.assert_array_equal(changed, [[-3840, 960], [47520, 47520]])
        np.testing.assert_array_equal(new.marks[0], [-5520, -720])
        again = session.retime(notes, changed, [dict(note=0, width_ms=80.0)])
        np.testing.assert_array_equal(again, [[-2880, 960], [47520, 47520]])

    def test_timing_edits_reject_overlap_clipping_and_invalid_values(self):
        notes = self.score
        old = self.expert.propose(notes, 96000)
        a = dict(note=0, width_ms=50.0)
        for edits in (
            [a, a],
            [{}],
            [dict(note=-1, width_ms=20.0)],
            [dict(note=1, width_ms=40.0)],
            [dict(note=True, landing_ms=20.0)],
            [dict(note=0, width_ms=None)],
            [dict(note=0, width_ms=-1.0)],
            [dict(note=0, landing_ms=float("nan"))],
            [dict(note=0, landing_ms=200.0)],
            [dict(note=0, landing_ms=-210.0, width_ms=60.0)],
            [dict(note=0, shift=1.0)],
            None,
            {},
        ):
            with self.assertRaises(ValueError):
                self.expert.propose(notes, 96000, timing_edits=edits)
        with self.assertRaises(ValueError):
            session.retime(notes, old.marks.astype(float), [])
        with self.assertRaises(ValueError):
            session.retime(notes, old.marks[::-1], [])

    def test_motion_summary_and_abstention(self):
        t = np.arange(500) * 0.005
        f = 36.0 * np.cos(2.0 * np.pi * 5.5 * t) - 700.0 + 10.0 * t
        mask = np.ones(len(t), bool)
        obs = style.observe(f, mask)
        self.assertAlmostEqual(obs.rate, 5.5, places=1)
        self.assertAlmostEqual(obs.depth, 36.0, delta=0.3)
        narrow = style.observe(f[:50], mask[:50])
        self.assertIsNone(narrow)
        self.assertEqual(style.options(self.gate, narrow), {})
        self.assertIsNone(style.observe(f, ~mask))
        self.assertIsNone(style.observe(10.0 * t, mask).rate)
        with self.assertRaises(ValueError):
            style.observe(f, mask.astype(float))
        with self.assertRaises(ValueError):
            style.observe(np.full(len(f), np.nan), mask)

    def test_user_choice_beats_example(self):
        with torch.no_grad():
            self.gate.score.weight.zero_()
            self.gate.score.bias.fill_(-10.0)
        ex = style.observe(np.zeros(500), np.ones(500, bool))
        p = self.expert.propose(self.score, 96000, example=ex, preference=1.0)
        self.assertFalse(p.performance.depth.any())
        q = self.expert.propose(self.score, 96000, example=ex, preference=1.0, vibrato=[1, 0])
        self.assertTrue(q.performance.depth.any())
        r = self.expert.propose(self.score, 96000, example=ex, preference=1.0, density=1.0)
        self.assertGreater(
            np.count_nonzero(r.performance.depth), np.count_nonzero(q.performance.depth)
        )
        np.testing.assert_array_equal(r.performance.center, q.performance.center)

    def test_scored_demonstration_keeps_only_sustain_statistics(self):
        t = np.arange(0, 4 * 48000, 480)
        spans = [(i * 48000, (i + 1) * 48000) for i in range(4)]
        y = 32.0 * np.sin(2.0 * np.pi * 5.25 * t / 48000)
        y[t >= 3 * 48000] = 0.0
        demo = style.demonstration(spans, t, y)
        self.assertEqual((demo.count, demo.periodic), (4, 3))
        self.assertAlmostEqual(demo.total_depth, 96.0, places=3)
        self.assertAlmostEqual(demo.total_rate, 15.75, places=3)
        transposed = style.demonstration(spans, t, y + 1200.0)
        self.assertAlmostEqual(demo.total_depth, transposed.total_depth, places=3)
        self.assertEqual((demo + demo).count, 8)
        self.assertEqual(style.Holds(2).options(), {})
        self.assertEqual(style.demonstration(spans, t[::10], y[::10]).options(), {})
        self.assertEqual(demo.options(motion=False), dict(scope="score", density=4.0 / 6.0))
        with self.assertRaises(ValueError):
            style.demonstration(spans, t[::-1], y)
        with self.assertRaises(ValueError):
            style.Holds(1, 2)
        with self.assertRaises(ValueError):
            style.demonstration(spans, t, np.full(len(t), np.nan))

    def test_motion_never_changes_explicit_gestures_or_center(self):
        hint = style.Holds(20, 18, 18.0 * 40.0, 18.0 * 7.0)
        controls = dict(preference=1.0, density=1.0, vibrato=[1, -1])
        p = self.expert.propose(self.score, 96000, **controls)
        q = self.expert.propose(self.score, 96000, example=hint, **controls)
        i = int((48000 + p.lead + 119) // 240)
        np.testing.assert_array_equal(p.performance.pitch[:i], q.performance.pitch[:i])
        np.testing.assert_array_equal(p.performance.center, q.performance.center)
        np.testing.assert_array_equal(p.performance.db, q.performance.db)
        self.assertGreater(np.max(abs(p.performance.pitch[i:] - q.performance.pitch[i:])), 1.0)
        explicit = self.expert.propose(self.score, 96000, example=hint, motion=None, **controls)
        np.testing.assert_array_equal(p.performance.pitch, explicit.performance.pitch)
        for bad in [(30.0, 10.0, 0.9), (0.0, 5.0, 1.0), (50.0, 5.0, 1.4), [1.0]]:
            with self.assertRaises(ValueError):
                self.expert.propose(self.score, 96000, motion=bad)

    def test_missing_vowel_is_a_distinct_automatic_path(self):
        model = completion.Completion().eval()
        v = session.Voice(self.bank, self.color, "voice", self.axis, model)
        other = replace(self.req, syllable="mi", uid=None)
        z, ev = v.predict([other, self.req])
        self.assertEqual([q.match for q in ev], ["inferred_vowel", "pinned"])
        self.assertEqual(ev[0].ids, ("1",))
        self.assertEqual(z.shape, (2, 48))
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_array_equal(z[1], v.predict([self.req])[0][0])
        # A typo, lost pin or missing layer must not silently fabricate a take.
        for row in (
            replace(other, uid="1"),
            replace(other, uid="gone"),
            replace(other, layer="unknown"),
            replace(other, voice="elsewhere"),
        ):
            with self.assertRaises(ValueError):
                v.predict([row])
        with self.assertRaises(bank.MissingVowel):
            session.Voice(self.bank, self.color, "voice").predict([other])

    def test_relative_vowels_transfer_only_the_contrast(self):
        basis = torch.zeros(2, 5, 48)
        basis[0, 1, :2] = torch.tensor([0.2, -0.2])
        basis[1, 1, :2] = torch.tensor([0.1, -0.1])
        model = completion.RelativeVowels(basis).eval()
        slots = torch.zeros(2, 5, 48)
        slots[:, 0, 2:4] = torch.tensor([0.4, -0.4])
        mask = torch.zeros(2, 5, dtype=torch.bool)
        mask[:, :2] = True
        slots[:, 1] = torch.nan
        args = (mask, torch.tensor([1, 1]), torch.tensor([60.0, 72.0]), torch.zeros(2))
        y = model(slots, *args)
        torch.testing.assert_close(
            y[:, :4], torch.tensor([[0.2, -0.2, 0.4, -0.4], [0.3, -0.3, 0.4, -0.4]])
        )
        basis.add_(0.7)
        shifted = completion.RelativeVowels(basis).eval()
        torch.testing.assert_close(shifted(slots, *args), y)
        voice = session.Voice(self.bank, self.color, "voice", completer=model)
        val, records = voice.predict([replace(self.req, syllable="ki", uid=None)])
        self.assertEqual(records[0].match, "inferred_vowel")
        self.assertTrue(np.isfinite(val).all())
        with self.assertRaises(ValueError):
            completion.RelativeVowels(torch.ones(1, 5, 48))
        slots[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            model(slots, *args)

    def test_completion_cannot_see_its_own_target(self):
        model = completion.Completion().eval()
        slots = torch.randn((3, 5, 48), requires_grad=True)
        mask = torch.ones((3, 5), dtype=torch.bool)
        goal = torch.tensor([4, 0, 3])
        step = torch.arange(3)
        args = (mask, goal, torch.full((3,), 60.0), torch.zeros(3))
        output = model(slots, *args)
        masked = slots.detach().clone()
        masked[step, goal] = 1.0e5
        torch.testing.assert_close(output, model(masked, *args), atol=0.0, rtol=0.0)
        output.square().sum().backward()
        self.assertFalse(slots.grad[step, goal].any())
        self.assertTrue(slots.grad.abs().sum() > 0.0)
        mask[:] = False
        mask[step, goal] = True
        with self.assertRaises(ValueError):
            model(slots, *args)


if __name__ == "__main__":
    unittest.main()
