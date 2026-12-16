from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import joint_bank as jb
from tests.test_joint_render import files
from tests.test_tract import references
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.joint.render import Engine


class JointBankTests(unittest.TestCase):
    def test_crop_recovers_whole_wave_meter(self):
        score = jb.request(63, "i")
        self.assertEqual(len(score.notes), 11)
        self.assertEqual("".join(r.lyric for r in score.notes), "きしにみちひりぎじびぴ")
        ctx = jb.window(score)
        self.assertEqual(ctx.shape, (11, 48))
        t = np.arange(score.samples)/SR
        y = (.2*np.sin(2*np.pi*330*t)+.09*np.cos(2*np.pi*990*t)).astype(np.float32)
        truth = ac.analyze(y, version=ac.REFINED)
        idx = ctx[:, 16:32]
        pitch = np.full(ctx.shape, 1200*np.log2(330./440.))
        obs = jb.wave.analyze(y.reshape(-1, HOP)[ctx].reshape(len(ctx), -1), pitch)
        np.testing.assert_allclose(jb.centered(truth[idx, ac.ENV].mean(1)), obs[0], atol=1.e-6)
        self.assertTrue(obs[1].all())
        self.assertTrue((obs[2] == 1).all())
        self.assertEqual(obs[3].sum(), 0)

    def test_failed_windows_and_ties_do_not_win(self):
        x = np.zeros(32)
        self.assertEqual(-1, jb.classify(x, True, [x, x]))
        self.assertEqual(-1, jb.classify(x, False, [x, x+1]))
        self.assertEqual(1, jb.classify(x, True, [x+1, x]))
        self.assertEqual(-1, jb.classify(x, True, [x+np.nan, x]))

    def test_calibration_does_not_consume_holdout(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as root:
            engine = Engine(*files(Path(root)))
            refs = references()
            row = jb.bt.Layer("fake", 61, refs, {}, [])
            with patch.object(jb.vp.Profile, "fit") as before:
                bank, _ = jb.prepare(engine, object(), row, "u")
                self.assertEqual("".join(r.vowel for r in before.call_args.args[1]), "aieo")
                refs[2].envelope[:] = 1.e6
                masked, _ = jb.prepare(engine, object(), row, "u")
                np.testing.assert_array_equal(bank.vowels, masked.vowels)
            prediction = engine.prepare(jb.request(61, "u"))
            low = jb.edit(prediction, -1200)
            np.testing.assert_array_equal(prediction.controls[:, :ac.PITCH], low.controls[:, :ac.PITCH])
            np.testing.assert_array_equal(low.plan.pitch, prediction.plan.pitch-1200)
