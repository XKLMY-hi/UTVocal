from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import aligned_cache as cache, joint_examples as ex, joint_objective as jo, train_joint as trainer
from utvocal import acoustic as am, analysis_v2 as ac
from utvocal.articulation import Mora
from utvocal.dsp import HOP, SR
from utvocal.joint import acoustics as ja, sequence as seq, tract as tr
from utvocal.joint.recordings import Phone, Note
from utvocal.provenance import sha256


def fake_field():
    return tr.Field(tr.zero_gain(np.random.default_rng(444).normal(0., .12, (tr.K, tr.B, tr.N))))


def target(singer, index, split="train"):
    interval = SR//5
    frames = np.zeros((240, ac.CHANNELS), np.float32)
    rng = np.random.default_rng(891+index+(100 if singer == "pjs" else 0))
    phones = [Phone("_", 0, interval//2), Phone("k", interval//2, interval)]
    for i, label in enumerate(tr.VOWELS, 1):
        phones.append(Phone(label, i*interval, (i+1)*interval))
    frames[:, ac.LEVEL] = -.45
    frames[:, ac.BANDS] = -.65
    frames[:, ac.STRENGTH] = frames[:, ac.ACTIVE] = 1.
    frames[:, ac.ENV] = rng.uniform(-.8, 0., (len(frames), tr.N))
    frames[:, ac.PITCH] = -900.
    frames[:40, ac.LEVEL] = -2.3
    frames[:40, ac.STRENGTH] = frames[:40, ac.ACTIVE] = 0.
    key = singer+str(index)
    return cache.Target(singer, key, key, split, "a"*64, 240*HOP, "written", tuple(phones),
                        (Note(0, interval, None), Note(interval, 6*interval, 60)),
                        frames, np.zeros((240, 5), np.float32), np.zeros((116, 2), np.float32))


def examples():
    projection = ja.Projection(fake_field())
    data = [target(singer, i) for singer in ex.TRAIN for i in range(4)]
    candidates, obs = ex.crossfit(projection, data)
    train = [ex.example(r) for r in data]
    valid = [ex.example(target(s, 9, "valid")) for s in ex.TRAIN]
    full = {s:ex.profile(projection, obs[s]) for s in ex.TRAIN}
    table, counts = ex.templates(train)
    return train, valid, candidates, full, table, counts, {}


class JointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_score_uses_identical_landmarks_with_preroll_and_fractional_frame(self):
        cases = [([Mora(0, 18002, 64, "k", "o")], [[-3600, 0]], 18002, 3600),
                 ([Mora(2400, 14400, 60, "s", "o"), Mora(14400, 38400, 64, "r", "a"),
                   Mora(40800, SR, 64, "", "N")], [[240, 3120], [12720, 15240], [40800, 40800]], SR, 0)]
        for notes, marks, samples, lead in cases:
            timeline = am.design(notes, marks, samples, lead=lead)
            encoded = seq.proposed(notes, marks, samples, lead=lead)
            np.testing.assert_array_equal(timeline.on, encoded.on)
            self.assertEqual(encoded.features.shape, (len(timeline.on), seq.FEATURES))
            self.assertFalse(encoded.features[~encoded.on].any())
            for i, m in enumerate(notes):
                self.assertTrue((encoded.midi[encoded.on & (timeline.index == i)] == m.midi).all())
        with self.assertRaises(ValueError):
            seq.proposed(*cases[0][:3])

    def test_mapping_rests_and_no_measured_pitch_condition(self):
        self.assertEqual(seq.symbol("br"), seq.BREATH)
        self.assertEqual(seq.symbol("SP"), seq.REST)
        self.assertEqual(seq.symbol("en/iy"), seq.UNKNOWN)
        self.assertNotEqual(seq.symbol("I"), seq.symbol("i"))
        raw = target("nit", 1)
        x = ex.example(raw)
        altered = ex.example(replace(raw, frames=np.zeros_like(raw.frames), f0=raw.f0+500))
        for k in ("midi", "features", "tokens"):
            np.testing.assert_array_equal(getattr(x.sequence, k), getattr(altered.sequence, k))
        with self.assertRaises(ValueError):
            ex.example(replace(raw, singer="acv001"))
        with self.assertRaises(ValueError):
            seq.aligned(raw.phones, (), len(raw.frames))

    def test_crossfit_and_sampling(self):
        train, valid, candidates, full, table, _, _ = examples()
        for (s, k), choices in candidates.items():
            self.assertTrue(all(k not in p.songs and s == p.singer for p in choices))
            self.assertEqual(len(choices), 2)
        with self.assertRaises(ValueError):
            ex.templates(train+valid)
        with self.assertRaises(ValueError):
            ex.templates(train+[replace(train[0], singer="acv001")])
        first = train[0]
        with self.assertRaises(ValueError):
            jo.Batches(train, candidates | {(first.singer, first.song):[full[first.singer]]}, table, 64, 5)
        batcher = jo.Batches(train, candidates, table, 64, 5)
        i, j = batcher.indices(1, 8)
        np.testing.assert_array_equal(i, batcher.indices(1, 8)[0])
        self.assertTrue(np.all(i[:, 0]//240 == i[:, -1]//240))
        self.assertEqual(set(i[:, 0]//(4*240)), {0, 1})
        for mode in ja.MODES:
            parts = batcher.take(1, 8, mode, "cpu")
            model = ja.Model(mode, 48, (1, 2))
            out = model(*parts[:4])
            loss = jo.objective(out, *parts[4:])
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertTrue(np.isfinite(jo.evaluate(ja.Prior(model, table, None), valid, full)["score"]))
            with self.assertRaises(ValueError):
                jo.evaluate(ja.Prior(model, table, None), train, full)

    def test_fixed_response_is_explicit_and_pitch_edit_is_independent(self):
        items = [Mora(0, SR, 60, "", "i")]
        marks = [[0, 0]]
        timing = am.design(items, marks, SR, pitch=np.full(200, -900.))
        timeline = seq.proposed(items, marks, SR)
        table = np.zeros((seq.COUNT, am.OUT), np.float32)
        table[:, :2] = [-.5, .95]
        core = ja.Model("fixed", 48, (1,), block_register=True)
        for p in core.parameters():
            p.data.zero_()
        field = fake_field()
        projection = ja.Projection(field)
        voice = ja.Prior(core, table, projection)
        u = tr.zero_gain(np.random.default_rng(22).uniform(-.12, .12, (5, 32)))
        bank = projection.bank(u)
        original = voice.predict(timeline, bank, plan=timing)
        after = voice.predict(timeline, bank, plan=replace(timing, pitch=timing.pitch+500))
        naked = voice.predict(timeline, plan=timing)
        np.testing.assert_array_equal(after[:, :ac.PITCH], original[:, :ac.PITCH])
        np.testing.assert_array_equal(after[:, ac.PITCH], np.full(200, -400.))
        np.testing.assert_allclose(tr.zero_gain(original[0, ac.ENV]), field.predict(60, 1, u), atol=1.e-6)
        self.assertGreater(abs(original[:, ac.ENV]-naked[:, ac.ENV]).max(), .02)
        np.testing.assert_array_equal(original[:, ac.BANDS], naked[:, ac.BANDS])
        with self.assertRaises(ValueError):
            voice.predict(timeline, bank, plan=replace(timing, on=~timing.on))

    def test_no_absolute_note_in_blocked_shape_head(self):
        model = ja.Model("fixed", 48, (1, 2), block_register=True).eval()
        tokens = torch.zeros(2, 64, 3, dtype=torch.long)
        color = torch.zeros(2, 64, tr.N)
        x = torch.randn(2, 64, seq.FEATURES)
        midi = torch.full((2, 64), 59)
        a = model(tokens, x, midi, color)
        b = model(tokens, x, midi+12, color)
        np.testing.assert_array_equal(a[..., ja.SHAPE].detach(), b[..., ja.SHAPE].detach())
        self.assertNotEqual(float((a[..., 0]-b[..., 0]).abs().mean().detach()), 0.)

    def test_restart_reproduces_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/"fields"/"model.json"
            path.parent.mkdir()
            fake_field().save(path, {})
            args = trainer.parser().parse_args(["--data", str(root/"data"), "--field", str(path),
                                                "--out", str(root/"run"), "--mode", "guided", "--batch", "2",
                                                "--width", "48", "--length", "64", "--steps", "4", "--interval", "2"])
            sample = examples()
            writer = trainer.write

            def interrupted(p, *a, **kw):
                writer(p, *a, **kw)
                if p.name == "latest.pt":
                    raise InterruptedError

            signature = dict(field=sha256(path))
            with patch.object(ex, "prepare", return_value=sample), \
                    patch.object(trainer, "signature", return_value=signature):
                trainer.train(args)
                active = args.out
                args.out = root/"continued"
                with patch.object(trainer, "write", side_effect=interrupted), self.assertRaises(InterruptedError):
                    trainer.train(args)
                args.resume = True
                summary = trainer.train(args)
                self.assertEqual(summary["resumed_from"], 2)
                final = torch.load(active/"latest.pt", weights_only=True)
                resumed = torch.load(args.out/"latest.pt", weights_only=True)
                for key, x in final["network"].items():
                    torch.testing.assert_close(x, resumed["network"][key], atol=0., rtol=0.)
                model, proof = ja.Prior.load(args.out/"best.pt", path)
                self.assertEqual(proof, signature)
                self.assertEqual(model.model.mode, "guided")
                path.write_text("{}", encoding="utf8")
                with self.assertRaises(ValueError):
                    ja.Prior.load(args.out/"best.pt", path)
