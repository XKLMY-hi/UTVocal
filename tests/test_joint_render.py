import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from tests.test_breath import model as breathe
from tests.test_joint import fake_field
from tests.test_tract import references
from utvocal import acoustic as am, articulation as art, analysis_v2 as ac
from utvocal.__main__ import main
from utvocal.dsp import SR
from utvocal.joint import acoustics as ja, profile as jp, render, sequence as seq
from utvocal.provenance import sha256
from utvocal.score import Note, Score
from utvocal.tuning import Tuner, CHANNELS
from utvocal.v2 import EditableCodec, ModelConfig, FORMAT


def files(root):
    timing, pitch, field = [root/(k+".json") for k in ("timing", "pitch", "field")]
    Tuner(((np.zeros((CHANNELS, 1)), np.zeros(1)),), {}).save(pitch)
    base = np.zeros((len(art.INITIALS), 2))
    base[art.INITIALS.index("k")] = [-43, 20]
    art.Timing(np.zeros((art.CHANNELS, 2)), base).save(timing, {})
    fake_field().save(field, {})
    table = torch.zeros((seq.COUNT, am.OUT))
    table[:, 0] = -.45
    table[:, 1] = .95
    table[seq.BREATH, 1] = 0.
    name = root/"model.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(881)
        arch = dict(mode="guided", width=48, dilations=[1, 2])
        params = ja.Model(**arch)
        proof = dict(timing=sha256(timing), tuner=sha256(pitch), field=sha256(field))
        torch.save(dict(format=ja.FORMAT, architecture=arch, proof=proof, table=table,
                        network=params.state_dict()), name)
    return name, field, timing, pitch


class JointRender(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.args = files(self.root)
        self.path = self.root/"voice.json"
        self.code = jp.Profile.fit(fake_field(), sha256(self.args[1]), references())
        self.code.save(self.path)
        self.score = Score((Note("か", 57, 0, SR), Note("い", 60, SR, SR*2)), SR*2+157)

    def test_profile_privacy_and_duplicate_recordings(self):
        refs = references()
        loaded = jp.Profile.load(self.path)
        self.assertEqual(loaded.coverage, (1, 1, 1, 1, 1))
        self.assertFalse(loaded.code.flags.writeable)
        np.testing.assert_array_equal(loaded.code, self.code.code)
        np.testing.assert_allclose(loaded.code, fake_field().prepare(refs), atol=1.e-7)
        repeated = [*refs, replace(refs[0], source="private_file")]
        more = jp.Profile.fit(fake_field(), loaded.field, reversed(repeated))
        np.testing.assert_array_equal(loaded.code, more.code)
        new = self.root/"sub"/"more.json"
        more.save(new)
        doc = json.loads(new.read_text())
        self.assertNotIn("private_file", new.read_text())
        self.assertEqual(set(doc), {"format", "vowels", "field", "coverage", "code"})
        for bad in ([], [refs[0]]*2, [None]):
            with self.assertRaises(ValueError):
                jp.Profile.fit(fake_field(), loaded.field, bad)
        with self.assertRaises(ValueError):
            replace(loaded, coverage=(0,)*5)
        with self.assertRaises(ValueError):
            replace(loaded, code=loaded.code+1.)
        with self.assertRaises(FileExistsError):
            loaded.save(self.path)
        malformed = self.root/"malformed.json"
        malformed.write_text(json.dumps(dict(doc, code=[[True]*32]*5)))
        with self.assertRaises(ValueError):
            jp.Profile.load(malformed)

    def test_pitch_plan_controls_independent_of_reference_and_breath(self):
        engine = render.Engine(*self.args, self.path, "mean75")
        plain = engine.preview(self.score)
        path = self.root/"breathing.json"
        breathe().save(path, {})
        plan = engine.preview(self.score, path)
        first = engine.prepare(self.score)
        np.testing.assert_array_equal(first.controls, engine.prepare(self.score, plan).controls)
        note = plan["breaths"]["notes"][0]
        self.assertTrue(note["suggested"])
        self.assertFalse(note["enabled"])
        note["enabled"] = True
        changed = engine.prepare(self.score, plan)
        np.testing.assert_array_equal(changed.plan.pitch, first.plan.pitch)
        np.testing.assert_array_equal(changed.spans, first.spans)
        self.assertLess(np.mean(changed.controls[:, ac.STRENGTH]), np.mean(first.controls[:, ac.STRENGTH]))
        edit = copy.deepcopy(plain)
        edit["cents_from_A4"] = (first.plan.pitch+100.).tolist()
        with patch.object(Tuner, "predict", side_effect=AssertionError("Retuned manually set pitch")):
            out = engine.prepare(self.score, edit)
        np.testing.assert_array_equal(out.controls[:, :ac.PITCH], first.controls[:, :ac.PITCH])
        np.testing.assert_array_equal(out.plan.pitch, first.plan.pitch+100.)
        self.assertGreater(out.plan.lead, 0)
        neutral = render.Engine(*self.args, correction="mean75").prepare(self.score, plain)
        self.assertGreater(np.max(abs(neutral.controls[:, ac.ENV]-first.controls[:, ac.ENV])), .01)
        np.testing.assert_array_equal(neutral.plan.pitch, first.plan.pitch)

    def test_mismatches_fail_before_render(self):
        engine = render.Engine(*self.args, self.path)
        state = engine.preview(self.score)
        for args in (dict(lead=0), dict(score_sha256="bad"), dict(breaths={"notes":[]}),
                     dict(cents_from_A4=[float("nan")]*len(state["cents_from_A4"]))):
            with self.assertRaises(ValueError):
                engine.prepare(self.score, dict(state, **args))
        bad = self.root/"wrong.json"
        replace(self.code, field="a"*64).save(bad)
        with self.assertRaises(ValueError):
            render.Engine(*self.args, bad)
        with self.assertRaises(ValueError):
            render.Engine(*self.args, self.path, "unknown")
        self.args[2].write_text(self.args[2].read_text()+"\n")
        with self.assertRaises(ValueError):
            render.Engine(*self.args, self.path)

    def test_cli_loose_vowels_remove_bank_then_render(self):
        bank = self.root/"bank"
        bank.mkdir()
        signal = np.arange(SR//2)/SR
        for label, hz in (("a", 330.), ("o", 350.)):
            sf.write(bank/(label+".wav"), .12*np.sin(2*np.pi*hz*signal), SR)
        model, field, timing, tuner = map(str, self.args)
        score = self.root/"score.ust"
        score.write_text("[#SETTING]\nTempo=120\n[#0000]\nLyric=か\nNoteNum=59\nLength=480\n"
                         "[#0001]\nLyric=し\nNoteNum=62\nLength=480\n[#TRACKEND]\n", encoding="utf8")
        codec = self.root/"codec.pt"
        config = ModelConfig(width=32, depth=1, encoder_depth=1, synthesis="anchored", tokens_per_block=4)
        torch.save(dict(format=FORMAT, step=0, model=EditableCodec(config).state_dict(),
                        provenance=dict(recipe=dict(model=asdict(config), analysis=ac.REFINED))), codec)
        breath = self.root/"breath.json"
        breathe().save(breath, {})
        args = ["--timing", timing, "--tuner", tuner]
        info, profile, preview, report = [str(self.root/(k+".json")) for k in ("index", "output", "plan", "report")]
        with patch("builtins.print"):
            main(["loose", str(bank), info, "--japanese"])
            main(["joint-profile", str(bank), profile, "--field", field, "--sample-index", info])
            self.assertEqual(jp.Profile.load(Path(profile)).coverage, (1, 0, 0, 0, 1))
            bank.rename(self.root/"offline")
            main(["score-plan", str(score), preview, "--breath-model", str(breath), *args])
            main(["score-render", str(score), report, "--joint-model", model, "--field", field, *args,
                  "--profile", profile, "--pitch", preview, "--anchor", "mean75", "--checkpoint", str(codec)])
        summary = json.loads(Path(report).read_text())
        self.assertEqual(summary["anchor"], "mean75")
        self.assertEqual(summary["samples"], SR+summary["lead"])
        self.assertGreater(summary["rms"], .001)
        self.assertTrue(np.isfinite(summary["peak"]))
        self.assertEqual(summary["profile"], sha256(Path(profile)))
