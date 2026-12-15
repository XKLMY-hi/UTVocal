import dataclasses
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments import check_acoustic as audit
from experiments import acoustic_diagnostics as diag
from experiments.check_pitch import track
from utvocal import acoustic as am, analysis_v2 as ac, articulation as art, performance as perf
from utvocal.dsp import HOP, SR
from utvocal.expression import Expression
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score, score_key
from utvocal.tuning import CHANNELS, Tuner
from utvocal.v2 import EditableCodec, FORMAT, ModelConfig


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        root = Path(root.name)
        self.pitch = root/"tuner.json"
        self.timing = root/"timing.json"
        self.acoustic = root/"acoustic.pt"
        Tuner(((np.zeros((CHANNELS, 1)), np.zeros(1)),), {}).save(self.pitch)
        base = np.zeros((len(art.INITIALS), 2))
        base[art.INITIALS.index("k")] = [-40, 20]
        art.Timing(np.zeros((art.CHANNELS, 2)), base).save(self.timing, {})
        config = dict(width=16, dilations=[])
        table = torch.zeros((am.STATES, am.OUT))
        table[:, 0] = -.45
        table[:, 1] = 1.
        table[:, 2:34] = torch.linspace(0., -1.6, 32)
        table[:, 34:46] = torch.linspace(0., -1.2, 12)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4181)
            network = am.AcousticModel(**config)
            for param in network.parameters():
                param.data.zero_()
            torch.save(dict(format=am.FORMAT, config=config, table=table, network=network.state_dict(),
                            provenance={"timing":sha256(self.timing), "tuner":sha256(self.pitch)}), self.acoustic)
            cfg = ModelConfig(width=32, depth=1, encoder_depth=1, synthesis="anchored", tokens_per_block=4)
            torch.save(dict(format=FORMAT, step=0, model=EditableCodec(cfg).state_dict(),
                            provenance=dict(recipe=dict(model=dataclasses.asdict(cfg), analysis=ac.REFINED))),
                       root/"v2.pt")
        self.codec = V2Codec(root/"v2.pt")
        self.voice = perf.ScoreVoice(self.acoustic, self.timing, self.pitch)
        self.score = Score((Note("か", 57, 0, 12000), Note("い", 60, 18000, 35000)), 37007)
        self.pred = self.voice.prepare(self.score)

    def test_rests_pre_roll_and_non_block_aligned_tail(self):
        p = self.pred
        self.assertEqual(p.plan.lead, 1920)
        self.assertEqual(p.score_sha256, score_key(self.score))
        self.assertNotEqual(len(p.plan.pitch)%4, 0)
        for branch in ("zero", "noise"):
            y = perf.synthesize(self.codec, p, kind=branch)
            self.assertEqual(len(y), 37007+1920)
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(y[:12000].any())
            np.testing.assert_array_equal(y[12000+1920:18000+1920], 0.)
            np.testing.assert_array_equal(y[35000+1920:], 0.)
            np.testing.assert_array_equal(y, perf.synthesize(self.codec, p, kind=branch))
            self.assertLess(abs(np.nanmedian(track(y[:12000]))-220), 1.)

    def test_manual_edit_is_absolute_and_separate(self):
        p = self.pred
        edited = p.with_pitch(p.plan.pitch+1200)
        y = perf.synthesize(self.codec, edited)
        self.assertLess(abs(np.nanmedian(track(y[:12000]))-440), 1.)
        np.testing.assert_array_equal(p.controls[:, :ac.PITCH], edited.controls[:, :ac.PITCH])
        self.assertEqual(p.plan.pitch[0], -1200)
        for pitch in ([0.], np.full_like(p.plan.pitch, np.inf)):
            with self.assertRaises(ValueError):
                p.with_pitch(pitch)

    def test_expression_alignment_and_repeatability(self):
        p = self.pred
        neutral = Expression.compile(self.score, p.plan.lead, {})
        y = perf.synthesize(self.codec, p)
        np.testing.assert_array_equal(y, perf.synthesize(self.codec, p, expression=neutral))
        stronger = Expression.compile(self.score, p.plan.lead, {"effort":[[0, .5], [700, .5]]})
        self.assertGreater(np.linalg.norm(perf.synthesize(self.codec, p, expression=stronger)), np.linalg.norm(y))
        with self.assertRaises(ValueError):
            perf.synthesize(self.codec, p, expression=dataclasses.replace(stronger, score_sha256="x"))
        with self.assertRaises(ValueError):
            perf.synthesize(self.codec, p, kind="unknown")

    def test_mismatched_priors_rejected(self):
        self.pitch.write_text(self.pitch.read_text()+"\n")
        with self.assertRaises(ValueError):
            perf.ScoreVoice(self.acoustic, self.timing, self.pitch)

    def test_paired_prior_matches_frozen_candidate_and_rejects_wrong_order(self):
        tmp = self.acoustic.parent/"temporal.pt"
        state = torch.load(self.acoustic, map_location="cpu", weights_only=True)
        state["config"]["dilations"] = [1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4182)
            state["network"] = am.AcousticModel(**state["config"]).state_dict()
        torch.save(state, tmp)
        paired = perf.PairedVoice(self.acoustic, tmp, self.timing, self.pitch)
        p = paired.prepare(self.score)
        expected = diag.candidate_frames("sharp", self.pred.controls, paired.temporal.predict(p.plan),
                                         paired.prior.predict(p.plan, use_model=False), p.plan)
        np.testing.assert_array_equal(p.controls, expected)
        np.testing.assert_array_equal(p.plan.pitch, self.pred.plan.pitch)
        with self.assertRaises(ValueError):
            perf.PairedVoice(tmp, self.acoustic, self.timing, self.pitch)
        state["table"][0, 0] += .02
        torch.save(state, tmp)
        with self.assertRaises(ValueError):
            perf.PairedVoice(self.acoustic, tmp, self.timing, self.pitch)

    def test_template_misses_are_counted_and_pitch_window_totals_are_fixed(self):
        template = np.zeros((2, 5, len(ac.KNOTS)))
        template[0, 1:] = 1.
        guesses = diag.retrieve(np.zeros((2, len(ac.KNOTS))), np.array([True, True]), template)
        np.testing.assert_array_equal(guesses, [0, 5])
        rows = diag.compare_labels(np.array([0, 2]), np.array([1, 2]), guesses)
        self.assertEqual((rows["lost"], rows["fixed"], rows["rejected"]), (1, 1, 1))
        self.assertEqual(rows["matrix"][2][5], 1)
        note = art.Mora(0, SR, 57, "", "a")
        plan = am.design((note,), [[0, 0]], SR)
        frames = self.voice.prior.predict(plan)
        frames[:SR//HOP//2, ac.STRENGTH] = 0.
        from types import SimpleNamespace
        stats = diag.pitch_outcomes(np.zeros(SR), SimpleNamespace(frames=frames), (note,), plan)
        for key in ("total", "hit", "missed", "octave"):
            self.assertEqual(stats["all"][key], sum(stats[k][key] for k in ("stable", "partial", "weak")))
        self.assertEqual(stats["all"]["missed"], stats["all"]["total"])
        self.assertGreater(stats["partial"]["total"], 0)

    def test_pitch_window_boundaries(self):
        note = art.Mora(0, 4*SR, 57, "", "a")
        plan = am.design((note,), [[0, 0]], note.end)
        pred = perf.from_plan(plan, (note,), [[0, 0]], self.voice.prior)
        wave = (.08*np.sin(2*np.pi*220*np.arange(note.end)/SR)).astype("float32")
        result = audit.pitch_windows(wave, pred, [note])
        self.assertEqual(result["0"]["n"], len(track(wave)))
        self.assertEqual(result["0"]["n"], result["0"]["hits"])
        measured = track(wave)
        missing = audit.pitch_windows(np.zeros_like(wave), pred, [note])
        self.assertEqual(missing["0"]["n"], len(measured))
        self.assertEqual(missing["0"]["hits"], 0)
