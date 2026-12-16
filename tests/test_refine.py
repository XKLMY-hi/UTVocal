from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import joint_auxiliary as aux, refine_data as rd, refine_score as rs, voicing_evidence as voice
from experiments import audit_refinement as audit
from tests.test_joint import fake_field, target
from utvocal import acoustic as am, analysis_v2 as ac
from utvocal.articulation import Mora
from utvocal.dsp import SR, HOP
from utvocal.joint import acoustics as ja, sequence as seq, tract as tr
from utvocal.joint.recordings import Phone


def grid(name, seed, n):
    rng = np.random.default_rng(seed)
    shape = (len(aux.ds.ANCHORS), tr.K)
    cells = np.zeros(shape, int)
    cells[3:3+n] = 1
    y = rng.normal(0., .07, (*shape, aux.ds.WIDTH))
    y[..., :tr.N] = tr.zero_gain(y[..., :tr.N])
    pitch = np.asarray(aux.ds.ANCHORS)[:, None]+rng.uniform(-1., 1., size=shape)
    return aux.fd.Grid(name, y, pitch, cells)


def sampled():
    return {"s":(grid("s", 1, 4), grid("s", 2, 5)), "t":(grid("t", 3, 3), grid("t", 4, 3))}


class RefineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_crop(self):
        v = aux.context(1, 73)
        x = rd.crop(v, 2*HOP, len(v.tokens))
        for name in ("tokens", "features", "midi"):
            np.testing.assert_array_equal(getattr(x, name)[:-2], getattr(v, name)[2:])
        self.assertTrue((x.midi[-2:] == seq.PAD).all())
        self.assertFalse(x.on[-2:].any())
        self.assertFalse(x.features[-2:].any())
        self.assertFalse(rd.crop(v, len(v.tokens)*HOP, 50).on.any())
        with self.assertRaises(ValueError):
            rd.crop(v, HOP+1, 2)

    def test_overvoicing_separate_from_pitch_success(self):
        row = target("nit", 1, "valid")
        last = row.phones[-1]
        row = replace(row, phones=row.phones[:-1]+(Phone("br", last.start, last.stop),))
        f0 = row.f0
        centers = np.arange(len(f0))*2*HOP+SR//40
        f0[centers >= last.start] = np.nan
        row.frames[-40:, ac.LEVEL] = -2.
        row.frames[-40:, ac.STRENGTH] = 0.
        items = [Mora(SR//5, row.samples, 61, "", "o")]
        script = seq.proposed(items, [[SR//5, SR//5]], row.samples)
        invented = row.frames.copy()
        invented[-40:, ac.LEVEL] = -.4
        invented[-40:, ac.STRENGTH] = 1.
        natural = voice.compare(row, items, row.frames, script, np.zeros(len(f0)))
        wrong = voice.compare(row, items, invented, script, np.zeros(len(f0)))
        self.assertEqual(natural["silent"]["periodic"], 0)
        self.assertGreater(wrong["silent"]["periodic"], 0)
        self.assertEqual(wrong["weak_breath_as_vowel"], wrong["silent"])
        self.assertEqual(wrong["weak"]["total"], wrong["weak"]["hit"])
        self.assertEqual(wrong["stable"], natural["stable"])
        total = voice.combine([natural, wrong])
        self.assertEqual(total["silent"]["measured"], 2*wrong["silent"]["total"])
        with self.assertRaises(ValueError):
            voice.combine([natural, voice.compare(row, items, row.frames)])
        with self.assertRaises(ValueError):
            voice.compare(row, items, invented, script, np.zeros(1))
        with self.assertRaises(ValueError):
            voice.compare(replace(row, f0=row.f0[:-1]), items, invented)

    def test_auxiliary_pairs_and_mask(self):
        field = fake_field()
        groups = sampled()
        a = aux.episodes(field, groups)
        b = aux.episodes(field, groups, reverse=True)
        self.assertEqual(len(a.note), (4*4+3*2)*tr.K)
        self.assertEqual(len(b.note), 2*len(a.note))
        for name in (0, 1):
            self.assertAlmostEqual(b.weights()[b.singer == name].sum(), .5)
        src, dst = groups["s"]
        with self.assertRaises(ValueError):
            aux.episodes(field, {"s":(src, src)})
        src.values[:, 2, :tr.N] *= -1.
        changed = aux.episodes(field, groups)
        active = (a.singer == 0) & (a.vowel == 2)
        np.testing.assert_array_equal(changed.actual, a.actual)
        np.testing.assert_allclose(changed.hidden[active], a.hidden[active], atol=1.e-12)
        self.assertGreater(abs(changed.full[active]-a.full[active]).max(), .001)
        with self.assertRaises(ValueError):
            replace(a, source=a.note.copy())

    def test_auxiliary_has_no_level_or_voicing_gradient(self):
        projection = ja.Projection(fake_field())
        table = np.zeros((seq.COUNT, am.OUT))
        groups = sampled()
        with self.assertRaises(ValueError):
            aux.Auxiliary(projection, table, groups, "train")
        with patch.object(aux.ds, "allowed", return_value=tuple(groups)):
            train = aux.Auxiliary(projection, table, groups, "train")
            valid = aux.Auxiliary(projection, table, groups, "valid")
        with self.assertRaises(ValueError):
            valid.draw(1, 2)
        for a, b in zip(train.draw(30, 16), train.draw(30, 16)):
            np.testing.assert_array_equal(a, b)
        model = ja.Model("guided", 48, (1, 2))
        loss = train.loss(model, 1, 12, "cpu")
        loss.backward()
        grad = model.other[-1].weight.grad
        self.assertGreater(float(grad[2:].abs().sum()), 0.)
        self.assertEqual(float(grad[:2].abs().sum()), 0.)
        self.assertGreater(float(model.envelope[-1].weight.grad.abs().sum()), 0.)
        with self.assertRaises(ValueError):
            valid.evaluate(model, "cpu")
        model.eval()
        with self.assertRaises(ValueError):
            train.evaluate(model, "cpu")
        stats = valid.evaluate(model, "cpu", chunk=16)
        self.assertEqual(set(stats), {"full", "hidden"})
        self.assertEqual(set(stats["full"]["model"]["detail"]), {"s", "t"})

    def test_risk_weights(self):
        songs = {"single":{"mean":.95}, "full":{"mean":.65}}
        held = {k:{"model":{"summary":{"mae_db":e}}} for k, e in (("full", 4.), ("hidden", 5.))}
        self.assertAlmostEqual(rs.selection(songs, held), .7*.8+.3*.75)

    def test_pcm_clock_aligns_preroll_and_has_two_targets(self):
        row = target("nit", 1, "valid")
        items = [Mora(0, SR, 69, "k", "a")]
        lead = 13*HOP
        plan = am.design(items, [[-lead, 0]], SR, lead=lead, pitch=np.zeros(200+13))
        row.f0[0] = [0., 60.]
        row.f0[1:] = [98., 102.]
        wave = np.sin(2.*np.pi*440.*np.arange(SR+lead)/SR).astype(np.float32)
        err, ref = audit.compare_pitch(wave, plan, row)
        self.assertEqual(len(err), len(row.f0))
        self.assertLess(err[0], 2.)
        self.assertTrue(np.isnan(ref[0]))
        self.assertAlmostEqual(ref[1], -100., delta=2.)
        self.assertTrue(np.isnan(err[-1]))
        with self.assertRaises(ValueError):
            audit.compare_pitch(wave[:-1], plan, row)
