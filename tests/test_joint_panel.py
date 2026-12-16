import unittest

import numpy as np

from tests.test_joint import target
from experiments import joint_panel as jp, joint_scores as scores, render_joint
from utvocal import acoustic, performance
from utvocal.articulation import Mora
from utvocal.dsp import HOP, SR
from utvocal.joint import recordings as rec


class PanelTests(unittest.TestCase):
    def test_holdout_includes_all_clips_from_a_song(self):
        songs = np.repeat(["a", "b", "c"], 10)
        labels = np.tile(np.arange(5), 6)
        notes = np.full(len(labels), 60)
        observed = np.random.default_rng(160).normal(size=(len(notes), 32))
        baseline = jp.gallery(songs, labels, notes, observed)
        changed = observed.copy()
        changed[songs == "a"] += 42.
        next_result = jp.gallery(songs, labels, notes, changed)
        np.testing.assert_array_equal(baseline[songs == "a"], next_result[songs == "a"])
        self.assertGreater(abs(baseline-next_result).max(), 1.)
        with self.assertRaises(ValueError):
            jp.gallery(songs[:10], labels[:10], notes[:10], observed[:10])

    def test_silent_errors_never_remove_denominator(self):
        rows = [target("nit", j, "valid") for j in range(4)]
        panel = jp.Panel(rows)
        silence = {row.key:row.frames.copy() for row in rows}
        for p in silence.values():
            p[:, 0] = -2.5
            p[:, 1] = 0.
        result = panel.measure(panel.extract(silence))
        self.assertEqual(result["all"]["rejected"], 20)
        self.assertEqual(result["all"]["total"], 20)
        self.assertEqual(result["all"]["correct"], 0)
        with self.assertRaises(ValueError):
            jp.Panel([target("nit", 0)])
        with self.assertRaises(ValueError):
            panel.masked(None, ())

    def test_pjs_lyric_mapping_preserves_note_clock(self):
        notes = [rec.Note(i*12000, (i+1)*12000, 60+i) for i in range(6)]
        moras, flags = scores.moras(notes, ["おー", "しぇ", "じぇっ", "うぉ", "ー", "せ－"])
        self.assertEqual([m.start for m in moras], [n.start for n in notes])
        self.assertEqual([m.midi for m in moras], [n.midi for n in notes])
        self.assertEqual([m.initial for m in moras], ["", "sh", "j", "w", "", "s"])
        self.assertEqual(moras[4].nucleus, "o")
        self.assertEqual(flags, dict(length_marks=2, continuations=1, unmodeled_closures=1))
        with self.assertRaises(ValueError):
            scores.moras(notes[:1], ["ー"])

    def test_score_alignment_pads_or_trims_only_at_end(self):
        frames = target("nit", 0).frames
        actual = scores.match(frames, 12*HOP, 234)
        np.testing.assert_array_equal(actual[:228], frames[12:])
        self.assertTrue((actual[228:, 0] < -2.).all())
        self.assertFalse(actual[228:, -1].any())
        np.testing.assert_array_equal(scores.match(frames, 0, 230), frames[:230])
        with self.assertRaises(ValueError):
            scores.match(frames, 1, 240)

    def test_pitch_evidence_counts_truncated_audio_after_preroll(self):
        row = target("nit", 1)
        notes = [Mora(0, len(row.frames)*HOP, 57, "k", "a")]
        plan = acoustic.design(notes, [[-2400, 0]], notes[0].end, lead=2400,
                               pitch=np.full(250, -1200.))
        pred = performance.Prediction(None, plan, row.frames, np.array([[-2400, notes[0].end]]), np.array([0]))
        audio = np.sin(2*np.pi*220.*np.arange(plan.lead+plan.samples)/SR).astype(np.float32)*.25
        matched = render_joint.evaluate_pitch(audio, pred, row, notes)
        self.assertGreater(matched["stable"]["total"], 80)
        self.assertEqual(matched["stable"]["hit"], matched["stable"]["total"])
        audio[-SR//2:] = 0.
        gaps = render_joint.evaluate_pitch(audio, pred, row, notes)
        self.assertEqual(gaps["stable"]["total"], matched["stable"]["total"])
        self.assertGreater(gaps["stable"]["missed"], 30)
        with self.assertRaises(ValueError):
            render_joint.evaluate_pitch(audio[:-1], pred, row, notes)
