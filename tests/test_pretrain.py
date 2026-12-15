import contextlib
import copy
import dataclasses
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from utvocal.pretrain import audit, corpus, features, nitech, review, runner
from utvocal import analysis_v2 as ac
from utvocal.pretrain.sampling import Sampler
from utvocal.v2 import ModelConfig


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.data = cls.root/"pcm"
        cls.controls = cls.root/"features"
        with contextlib.redirect_stdout(io.StringIO()):
            cls.meta = corpus.prepare(cls.root/"none", cls.data, synthetic_only=True, takes=1)
            features.build(cls.data, cls.controls)

    def test_split_by_source(self):
        self.assertEqual(corpus.source_role("vocalset/female6"), "valid")
        self.assertEqual(corpus.source_role("vocalset/male5"), "test")
        self.assertEqual(corpus.source_role("lux/lux"), "train")
        self.assertEqual(corpus.source_role(nitech.FAMILY), "train")
        with self.assertRaises(ValueError):
            corpus.source_role("nitech/unknown")
        with self.assertRaises(ValueError):
            corpus.prepare(self.root/"empty", self.root/"invalid", synthetic_only=True, with_nitech=True)
        self.assertIsNone(corpus.vocal_meta("FULL/male8/excerpts/vibrato/m9_caro_vibrato.wav"))
        item = corpus.vocal_meta("FULL/female5/arpeggios/straight/f5_arpeggios_straight_o.wav")
        self.assertEqual((item["family"], item["vowel"]), ("vocalset/female5", "o"))
        with self.assertRaises(ValueError):
            corpus.source_role("private/someone")
        with self.assertRaises(ValueError):
            corpus.validate(self.meta, full=True)
        for prop in ("split", "family", "pcm_sha256", "source_sha256", "start", "id"):
            altered = copy.deepcopy(self.meta)
            altered["items"][-1][prop] = altered["items"][0][prop]
            with self.assertRaises(ValueError, msg=prop):
                corpus.validate(altered)

    def test_nitech_label_timelines(self):
        # Two phones share one score note. The measured onset precedes the written note.
        mono = b"0 900000 pau\n900000 1400000 k\n1400000 3000000 a\n"
        full = (b"0 1000000 x-pau+k/E:xx]x\n1000000 3000000 pau-k+a/E:Db4]x\n"
                b"1000000 3000000 k-a+pau/E:Db4]x\n")
        labels = nitech.align(mono, full, 14400)
        self.assertEqual([v.midi for v in labels], [None,61,61])
        self.assertEqual(labels[1].start, 4320)
        self.assertEqual(labels[1].score_start, 4800)
        self.assertEqual(labels[1].score_start, labels[2].score_start)
        self.assertEqual(nitech.note("Gb4"), nitech.note("F#4"))
        with self.assertRaises(ValueError):
            nitech.note("C?4")
        for a,b,n in ((mono, full, 17000), (mono, full.replace(b"k-a+", b"k-i+"), 14400),
                      (mono, full.replace(b"1000000 3000000", b"1300000 3000000"), 14400),
                      (mono.splitlines()[0], full, 14400), (mono.replace(b"900000 14",b"9000010 14"), full,14400)):
            with self.assertRaises(ValueError):
                nitech.align(a,b,n)

    def test_hash_guards(self):
        for folder, name in [(self.data, "pcm.f32"), (self.controls, "frames.f32")]:
            with (folder/name).open("r+b") as stream:
                old = stream.read(1)
                stream.seek(0)
                stream.write(bytes([old[0]^1]))
                stream.flush()
                try:
                    with self.assertRaises(ValueError):
                        features.load(self.data, self.controls)
                finally:
                    stream.seek(0)
                    stream.write(old)
        features.load(self.data, self.controls)

    def test_pinned_extractor(self):
        info = json.loads((self.controls/"features.json").read_text(encoding="utf8"))
        self.assertEqual(features.extractor(info),ac.VERSION)
        for key in ("analysis_sha256","periodicity_sha256","format"):
            with self.assertRaises(ValueError):
                features.extractor(dict(info,**{key:"unknown"}))
        old = dict(info,analysis_sha256="126c128697151c3343401897252b1a7521d1c15b670f703eb73c6df6567787f5")
        del old["periodicity_sha256"]
        self.assertEqual(features.extractor(old),ac.VERSION)
        with self.assertRaises(ValueError):
            features.extractor(dict(old,format=ac.REFINED))
        with self.assertRaises(ValueError):
            features.load(self.data,self.controls,version=ac.REFINED)
        updated = self.root/"revised"
        with contextlib.redirect_stdout(io.StringIO()):
            info = features.build(self.data,updated,workers=1,version=ac.REFINED)
            checked = audit.check(self.data,updated,blocks=24,full=False)
        self.assertEqual(info["format"],ac.REFINED)
        self.assertEqual(checked["analysis"],ac.REFINED)
        with self.assertRaises(ValueError):
            features.load(self.data,updated,version=ac.VERSION)
        self.assertIn("utvocal.periodicity",runner.fingerprint())
        with self.assertRaises(ValueError):
            features.build(self.data,self.root/"unknown",version="invalid")

    def test_sampler(self):
        args = features.load(self.data, self.controls)
        train = Sampler(*args, split="train", blocks=17, seed=43)
        valid = Sampler(*args, split="valid", blocks=17, seed=43)
        self.assertTrue(set(train.names).isdisjoint(valid.names))
        crops = train.batch(134, 5)
        self.assertEqual(crops, train.batch(134, 5))
        self.assertNotEqual(crops, train.batch(135, 5))
        x, p = train.tensors(crops, "cpu")
        self.assertEqual(x.shape, (5, 17*960))
        self.assertEqual(p.shape[1], 17*4)
        with self.assertRaises(ValueError):
            valid.batch(1, 1)
        with self.assertRaises(ValueError):
            train.tensors(valid.panel(1), "cpu")
        with self.assertRaises(ValueError):
            train.tensors([dataclasses.replace(crops[0], start=-1)], "cpu")
        x0, p0 = train.tensors([dataclasses.replace(crops[0], gain_db=0.)], "cpu")
        torch.testing.assert_close(x[0], x0[0]*10**(crops[0].gain_db/20))
        torch.testing.assert_close(p[0, :, -2:], p0[0, :, -2:])
        self.assertAlmostEqual(float((p[0, :, 0]-p0[0, :, 0]).mean()),
                               np.log(10)*crops[0].gain_db/100, places=6)

    def test_exact_resume(self):
        cfg = runner.Recipe(model=ModelConfig(width=32, depth=1, encoder_depth=1,
                                             synthesis="anchored", tokens_per_block=2), purpose="smoke",
                            steps=4, warmup=1, batch=1, blocks=8, validation_every=2, save_every=2,
                            per_family=1, accumulate=2)
        def run(name, **options):
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run(self.data, self.controls, cfg, self.root/name, "cpu", **options)

        run("entire")
        run("start", stop_after=2)
        ckpt = self.root/"start/resume.pt"
        run("continued", resume=ckpt)
        for name in ("last.pt", "best.pt"):
            x, y = [torch.load(self.root/folder/name, weights_only=True) for folder in ["entire", "continued"]]
            self.assertEqual(x["step"], y["step"])
            for key, tensor in x["model"].items():
                self.assertTrue(torch.equal(tensor, y["model"][key]), key)
        histories = [json.loads((self.root/folder/"validation.json").read_text())
                     for folder in ("entire", "continued")]
        self.assertEqual(histories[0], histories[1])
        self.assertEqual([r["step"] for r in histories[0]], [0, 2, 4])
        check = review.review(self.root/"start", price=2.5)
        plan = check["projection"]
        self.assertTrue(check["local_code_matches"])
        self.assertFalse(check["complete"])
        self.assertEqual(plan["steps_left"],2)
        self.assertAlmostEqual(plan["estimated_remaining_compute_charge"],plan["estimated_remaining_hours"]*2.5)
        self.assertTrue(review.review(self.root/"continued")["complete"])
        with self.assertRaisesRegex(ValueError, "hourly"):
            review.review(self.root/"continued",price=float("nan"))
        with self.assertRaisesRegex(ValueError, "Audit"):
            review.review(self.root/"continued",audit=dict(blocks=9))
        log = self.root/"continued/train.jsonl"
        log.write_text("",encoding="utf8")
        with self.assertRaisesRegex(ValueError, "log"):
            review.review(self.root/"continued")
        histories[0][1]["score"] += 1.
        with self.assertRaisesRegex(ValueError,"score"):
            review.check_history(histories[0],cfg,4)
        wrong = self.root/"entire/last.pt"
        state = torch.load(wrong,weights_only=True)
        state["model"]["spectrum_head.bias"][0] += 1.
        torch.save(state,wrong)
        with self.assertRaisesRegex(ValueError, "Weights"):
            review.review(self.root/"entire")
        cfg = dataclasses.replace(cfg, lr=cfg.lr*.5)
        with self.assertRaisesRegex(ValueError, "identical"):
            run("mismatch", resume=ckpt)
