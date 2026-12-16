import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.test_joint_render import files
from tests.test_tract import references
from utvocal import acoustic, articulation
from utvocal.__main__ import main
from utvocal.joint import intonation, options, profile, render, scaling, tract
from utvocal.provenance import sha256
from utvocal.score import read_ust
from utvocal.tuning import Tuner


class JointOptions(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.args = files(self.root)
        self.score = self.root/"score.ust"
        self.score.write_text("[#0000]\nLyric=か\nNoteNum=59\nLength=480\n"
                              "[#0001]\nLyric=し\nNoteNum=62\nLength=480\n[#TRACKEND]\n", encoding="utf8")

    def test_cli_absolute_transitions_and_no_extra_tuning(self):
        _, _, timing, pitch = self.args
        path = self.root/"transitions.json"
        out = self.root/"preview.json"
        w = np.zeros((2, intonation.CHANNELS))
        w[:, 0] = (0., .45)
        m = intonation.Model(w, dict(recipe=dict(baseline=sha256(pitch))))
        m.save(path)
        args = ["score-plan", str(self.score), str(out), "--timing", str(timing), "--tuner", str(pitch),
                "--connection-style", "0.7"]
        with patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                main(args)
        with patch.object(Tuner, "predict", side_effect=AssertionError("Double prediction")), patch("builtins.print"):
            main([*args, "--intonation", str(path)])
            preview = json.loads(out.read_text())
            self.assertEqual(preview["intonation"], dict(model=sha256(path), connection_style=.7))
            score = read_ust(self.score)
            units = acoustic.units(articulation.from_score(score))
            expect = m.predict(units, score.samples, preview["lead"], style=.7)
            np.testing.assert_array_equal(preview["cents_from_A4"], expect)
            engine = render.Engine(*self.args)
            np.testing.assert_array_equal(engine.prepare(score, preview).plan.pitch, expect)
            preview["cents_from_A4"] = (expect+100.).tolist()
            np.testing.assert_array_equal(engine.prepare(score, preview).plan.pitch, expect+100.)
        with self.assertRaises(ValueError):
            options.Transitions.load(path, "e"*64)

    def test_atlas_import_persists_only_a_small_profile(self):
        field = self.args[1]
        model = tract.Field.load(field)[0]
        atlas = scaling.Atlas.from_field(model, sha256(field))
        path = self.root/"atlas.json"
        bank = self.root/"voice"
        bank.mkdir()
        atlas.save(path)
        report = self.root/"code.json"
        args = ["joint-profile", str(bank), str(report), "--field", str(field), "--atlas", str(path)]
        with patch("builtins.print"), patch(
                "utvocal.bank_timbre.collect", return_value=(references()[:4], {})):
            main(args)
            self.assertEqual(profile.Profile.load(report).coverage, (1, 1, 1, 1, 0))
            self.assertNotIn("atlas", report.read_text())
            with patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    main([*args[:2], str(bank/"private.json"), *args[3:]])
