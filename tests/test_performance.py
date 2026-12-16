import dataclasses
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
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
from utvocal import score_commands
from utvocal.__main__ import main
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
        for branch in ("zero", "noise", "balanced"):
            y = perf.synthesize(self.codec, p, kind=branch)
            self.assertEqual(len(y), 37007+1920)
            self.assertTrue(np.isfinite(y).all())
            self.assertTrue(y[:12000].any())
            np.testing.assert_array_equal(y[12000+1920:18000+1920], 0.)
            np.testing.assert_array_equal(y[35000+1920:], 0.)
            np.testing.assert_array_equal(y, perf.synthesize(self.codec, p, kind=branch))
            self.assertLess(abs(np.nanmedian(track(y[:12000]))-220), 1.)

    def test_upper_estimator_follows_pitch_edits_and_respects_rests(self):
        from utvocal import code_texture, upper_prior
        path = self.pitch.with_name("upper.pt")
        model = upper_prior.Prior(upper_prior.Config(width=16, depth=1))
        proof = dict(codec=self.codec.checkpoint, model=sha256(Path(upper_prior.__file__)))
        model.save(path, dict(**proof, dry=False))
        model.save(path.with_suffix(".dry"), dict(**proof, dry=True))
        with self.assertRaises(ValueError):
            code_texture.Upper.load(self.codec, path.with_suffix(".dry"))
        upper = code_texture.Upper.load(self.codec, path)
        y = perf.synthesize(self.codec, self.pred, upper=upper)
        self.assertGreater(np.linalg.norm(y-perf.synthesize(self.codec, self.pred)), 1.e-5)
        np.testing.assert_array_equal(y, perf.synthesize(self.codec, self.pred, upper=upper))
        alt = self.pred.with_pitch(self.pred.plan.pitch+1200)
        higher = perf.synthesize(self.codec, alt, upper=upper)
        np.testing.assert_array_equal(higher[12000+1920:18000+1920], 0.)
        self.assertLess(abs(np.nanmedian(track(higher[:12000]))-440), 1.)
        with self.assertRaises(ValueError):
            perf.synthesize(self.codec, self.pred, upper=dataclasses.replace(upper, codec_hash="bad"))

    def test_conditional_codes_are_padded_locally_and_cannot_override_pitch(self):
        from utvocal import code_texture as ct, latent
        p = self.pred
        edit = p.with_pitch(p.plan.pitch+1200)
        a, b = [torch.tensor(s.controls)[None] for s in (p, edit)]
        channels = self.codec.model.config.latent//4
        for family, names in (("gaussian", ("mean", "gaussian")), ("flow", ("flow2", "flow4", "flow8"))):
            path = self.pitch.with_name(family+".pt")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(112)
                net = latent.Predictor(latent.Config(kind=family, channels=channels, width=16, depth=1))
            net.save(path, {"codec":self.codec.checkpoint, "dry":False})
            for name in names:
                source = ct.load(self.codec, name, path)
                self.assertEqual(source.fingerprint, sha256(path))
                with torch.inference_mode():
                    z = source.spectrum(self.codec, a, 14)
                    self.assertEqual(z.shape[1], len(p.plan.pitch))
                    self.assertTrue(torch.equal(z, source.spectrum(self.codec, b, 14)))
                    with self.assertRaises(ValueError):
                        source.spectrum(self.codec, a, -1)
                raw = perf.synthesize(self.codec, p, kind=source)
                np.testing.assert_array_equal(raw, perf.synthesize(self.codec, p, kind=source))
                higher = perf.synthesize(self.codec, edit, kind=source)
                self.assertEqual(len(raw), self.score.samples+p.plan.lead)
                np.testing.assert_array_equal(higher[12000+1920:18000+1920], 0.)
                self.assertLess(abs(np.nanmedian(track(higher[:12000]))-440), 1.)
            other = "flow2" if family == "gaussian" else "gaussian"
            with self.assertRaisesRegex(ValueError, "matching trained"):
                ct.load(self.codec, other, path)
        for kind, file in (("mean", None), ("noise", path), ("flow2", None), ("typo", None)):
            with self.assertRaises(ValueError):
                ct.load(self.codec, kind, file)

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

    def test_techniques_preserve_score_timing_and_edited_pitch(self):
        from utvocal import techniques as tc, texture
        model = texture.Texture(np.zeros(texture.COUNT), np.ones(texture.COUNT), excitation="shelf")
        pred = self.pred
        wet = tc.Techniques(self.score, pred.plan.lead, {"rough":.5}, texture=model)
        empty = tc.Techniques(self.score, pred.plan.lead, {})
        before = pred.controls.copy()
        original = perf.synthesize(self.codec, pred)
        np.testing.assert_array_equal(original, perf.synthesize(self.codec, pred, techniques=empty))
        varied = perf.synthesize(self.codec, pred, techniques=wet)
        self.assertEqual(len(original), len(varied))
        self.assertFalse(np.array_equal(original, varied))
        np.testing.assert_array_equal(varied, perf.synthesize(self.codec, pred, techniques=wet))
        self.assertFalse(varied[pred.plan.lead+12000:pred.plan.lead+18000].any())
        p = pred.with_pitch(pred.plan.pitch+1200.)
        edited = perf.synthesize(self.codec, p, techniques=wet)
        self.assertLess(abs(np.nanmedian(track(edited[2400:12000]))-440.), 3.)
        np.testing.assert_array_equal(before, pred.controls)
        with self.assertRaises(ValueError):
            perf.synthesize(self.codec, dataclasses.replace(pred, score_sha256="bad"), techniques=wet)

    def test_technique_template_and_invalid_controls(self):
        from utvocal import techniques as tc
        from utvocal.score import read_ust
        path = self.acoustic.parent/"style.json"
        main(["techniques", "examples/sora.ust", str(path)])
        score = read_ust(Path("examples/sora.ust"))
        self.assertEqual(json.loads(path.read_text(encoding="utf8")), tc.template(score))
        self.assertFalse(tc.Techniques.load(path, score, 0).provided.any())
        for bad in ({"unknown":.9}, {"belt":-.1}, {"breathy":1.001}, {"belt":.1}, {"rough":.4},
                    {"belt":.6, "breathy":.6}, {"rough":[[0., -.5], [1., 0.]]}):
            with self.assertRaises(ValueError):
                tc.Techniques(self.score, self.pred.plan.lead, bad)

    def test_full_score_pitch_meter_counts_dropouts_octaves_and_pre_roll(self):
        from experiments.score_benchmark import interiors
        score = Score((Note("あ", 69, 0, SR//2), Note("い", 69, SR, SR+SR//2)), 2*SR)
        lead = SR//10
        curve = np.zeros((score.samples+lead)//HOP)
        wave = np.zeros(score.samples+lead)
        t = np.arange(SR//2)/SR
        wave[lead:lead+len(t)] = .4*np.sin(2*np.pi*440*t)
        # A loud rest and the initial pre-roll do not enter either denominator.
        wave[:lead] = .2
        wave[lead+len(t):lead+SR] = .4*np.sin(2*np.pi*880*t)
        view = interiors(score, lead, curve, wave)
        self.assertEqual(view["25"], dict(frames=90, detected=45, within_50=45, octaves=0))
        self.assertEqual(view["80"]["frames"], 68)
        wave[lead+SR:lead+SR+len(t)] = .4*np.sin(2*np.pi*880*t)
        self.assertEqual(interiors(score, lead, curve, wave)["80"]["octaves"], 34)
        with self.assertRaises(ValueError):
            interiors(score, lead, curve[1:], wave)
        tiny = Score((Note("う", 64, 0, HOP),), HOP)
        self.assertEqual(interiors(tiny, 0, [0.], np.zeros(HOP))["25"]["frames"], 0)

    def test_grid_switch_preserves_analysis_and_can_be_reversed(self):
        from utvocal.high_grid import configure
        from utvocal.v2 import Carrier
        p = self.pred.with_pitch(self.pred.plan.pitch+1900)
        expression = Expression.compile(self.score, p.plan.lead, {"gender":.3})
        baseline = perf.synthesize(self.codec, p, expression=expression)
        tag = self.codec.cache_tag
        for rule in ("joint", "project"):
            configure(self.codec, rule)
            alt = perf.synthesize(self.codec, p, expression=expression)
            self.assertEqual(tag, self.codec.cache_tag)
            self.assertTrue(np.isfinite(alt).all())
            self.assertFalse(np.array_equal(baseline, alt))
            self.assertLess(abs(np.nanmedian(track(alt[:12000]))-220*2**(19/12)), 2.)
        configure(self.codec, "point")
        self.assertIs(type(self.codec.model.carrier), Carrier)
        np.testing.assert_array_equal(baseline, perf.synthesize(self.codec, p, expression=expression))
        with self.assertRaises(ValueError):
            configure(self.codec, "invalid")
        with self.assertRaises(ValueError):
            configure(None, "project")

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

    def test_edited_score_curve_bypasses_the_tuner_and_is_bound_to_the_score(self):
        s = self.voice
        state = score_commands.settings(self.score, s.timing, s.tuner, s.proof["timing"], s.proof["tuner"])
        paired = type("Paired", (), dict(proof=s.proof, timing=s.timing, tuner=s.tuner,
                                         predict=s.prior.predict))()
        state["cents_from_A4"] = (self.pred.plan.pitch+100).tolist()
        with patch.object(Tuner, "predict", side_effect=AssertionError("Do not retune hand edits")):
            pred = score_commands.with_settings(paired, self.score, state)
        np.testing.assert_array_equal(pred.plan.pitch, self.pred.plan.pitch+100)
        np.testing.assert_array_equal(pred.controls[:, :ac.PITCH], self.pred.controls[:, :ac.PITCH])
        for invalid in [dict(lead=1), dict(tuner=None), dict(cents_from_A4=state["cents_from_A4"][:-1]),
                        dict(score_sha256="x"), dict(cents_from_A4=[True]*len(pred.plan.pitch))]:
            with self.assertRaises(ValueError):
                score_commands.with_settings(paired, self.score, dict(state, **invalid))

    def test_loose_vowels_to_score_report_without_reading_target_recordings(self):
        root = self.timing.parent
        bank = root/"bank"
        bank.mkdir()
        x = np.arange(SR//2)/SR
        for name, f in [("a", 440.), ("i", 392.)]:
            sf.write(bank/(name+".wav"), .12*np.sin(2*np.pi*f*x), SR)
        state = torch.load(self.acoustic, map_location="cpu", weights_only=True)
        state["config"]["dilations"] = [1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2217)
            state["network"] = am.AcousticModel(**state["config"]).state_dict()
        t = root/"temporal.pt"
        torch.save(state, t)
        index = root/"index.json"
        profile = root/"profile.json"
        score = root/"solo.ust"
        score.write_text("[#SETTING]\nTempo=120\n[#0000]\nLyric=か\nNoteNum=57\nLength=480\n"
                         "[#0001]\nLyric=そ\nNoteNum=60\nLength=480\n[#TRACKEND]\n", encoding="utf8")
        curve = root/"pitch.json"
        summary = root/"summary.json"
        prior = ["--timing", str(self.timing), "--tuner", str(self.pitch)]
        models = [*prior, "--frame", str(self.acoustic), "--temporal", str(t)]
        with patch("builtins.print"):
            main(["loose", str(bank), str(index), "--japanese"])
            main(["profile", str(bank), str(profile), "--sample-index", str(index), *models])
            main(["score-plan", str(score), str(curve), *prior])
            with patch("utvocal.bank_timbre.read_entry", side_effect=AssertionError("No bank at render time")):
                main(["score-render", str(score), str(summary), "--checkpoint", str(root/"v2.pt"),
                      "--pitch", str(curve), "--profile", str(profile), *models])
        report = json.loads(summary.read_text())
        self.assertEqual(report["profile"], sha256(profile))
        self.assertEqual(report["samples"], SR+1920)
        self.assertGreater(report["rms"], 0.)
        self.assertEqual(len(list(root.glob("*.wav"))), 0)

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
