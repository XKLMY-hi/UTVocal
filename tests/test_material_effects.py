import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
import torch

from experiments.cv_completion import fixture
from experiments import material_expression as probe
from tests.test_completion import codec
from utvocal import material_effects as effects
from utvocal.__main__ import main
from utvocal.dsp import HOP, SR, SpectralTransform
from utvocal.expression import Expression, NAMES, template
from utvocal.phrase import PhraseRenderer
from utvocal.score import Note, Score, read_ust


class MaterialEffects(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bank = self.root/"bank"
        self.bank.mkdir()
        self.score = Score((Note("か", 66, 0, 19200), Note("か", 72, 31200, 50400)), 60000)
        x, t = fixture("plate", "k", "a", 9)
        sf.write(self.bank/"ka.wav", x, SR)
        (self.bank/"oto.ini").write_text(f"ka.wav=か,0,{t+30},0,{t},5\n", encoding="utf8")
        self.eng = PhraseRenderer(self.bank, codec(self.root))
        self.phrase = self.eng.prepare(self.score, flat=True)
        self.base = self.eng.render(self.phrase)

    def edited(self, params, p=None):
        e = Expression.compile(self.score, self.phrase.lead, params)
        return self.eng.render(self.phrase, p, expression=e, material_effects=True)

    def test_all_axes_without_human_carrier(self):
        np.testing.assert_array_equal(self.base, self.edited({k:0 for k in NAMES}))
        initial = self.phrase.sources[0].residual.clone()
        for k in NAMES:
            pos = self.edited({k:1.})
            neg = self.edited({k:-1.})
            self.assertTrue(np.isfinite(pos).all() and np.isfinite(neg).all())
            self.assertGreater(np.linalg.norm(pos-self.base), .001)
            self.assertGreater(np.linalg.norm(pos-neg), .001)
            np.testing.assert_array_equal(pos, self.edited({k:1.}, self.phrase.pitch+1200))
            np.testing.assert_array_equal(pos[20500+self.phrase.lead:25000+self.phrase.lead], 0.)
            np.testing.assert_array_equal(pos[50400+self.phrase.lead:], 0.)
        self.assertTrue(torch.equal(initial, self.phrase.sources[0].residual))

    def test_off_target_notes_and_default_effort_bit_exact(self):
        e = Expression.compile(self.score, self.phrase.lead, dict(effort=.7))
        normal = self.eng.render(self.phrase, expression=e)
        np.testing.assert_array_equal(normal, self.edited({"effort":.7}))
        y = self.edited({k:[[100, .7], [170, .4]] for k in NAMES})
        self.assertGreater(np.linalg.norm(y-self.base), .01)
        start, stop = self.phrase.lead+80*48, self.phrase.lead+190*48
        np.testing.assert_array_equal(y[:start], self.base[:start])
        np.testing.assert_array_equal(y[stop:], self.base[stop:])

    def test_non_material_rejected_and_silence_protected(self):
        other = PhraseRenderer(self.bank, codec(self.root, "auto"))
        p = other.prepare(self.score)
        ex = Expression.compile(self.score, p.lead, dict(gender=.8))
        with self.assertRaises(ValueError):
            other.render(p, expression=ex, material_effects=True)
        with self.assertRaises(ValueError):
            self.eng.render(self.phrase, material_effects=True)
        e = Expression.compile(self.score, self.phrase.lead, {k:1. for k in NAMES})
        for frames in (1, 3, 100):
            g = e.for_unit(self.phrase.units[0], np.arange(frames), "cpu")
            x = torch.zeros(1, frames*HOP)
            y = effects.apply(SpectralTransform(), x, g)
            self.assertTrue(torch.equal(x, y))
            with self.assertRaises(ValueError):
                effects.apply(SpectralTransform(), x[:, :-1], g)

    def test_real_command(self):
        ust = self.root/"sample.ust"
        ust.write_text("[#0000]\nLyric=か\nLength=480\nNoteNum=62\n", encoding="utf8")
        curve = self.root/"material.json"
        data = template(read_ust(ust))
        data["curves"] = dict(tension=.4, pressure=.3, gender=-.2, breath=.5, effort=-.1)
        curve.write_text(json.dumps(data), encoding="utf8")
        out = self.root/"out.wav"
        main(["render", str(self.bank), str(ust), str(out), "--mode", "material", "--material-effects",
              "--expressions", str(curve), "--checkpoint", str(self.root/"model.pt"), "--peak-dbfs", "-1"])
        x, rate = sf.read(out)
        self.assertEqual(rate, SR)
        self.assertGreater(abs(x).max(), .001)
        self.assertLessEqual(abs(x).max(), 10**(-1./20))

    def test_report_is_serializable_and_paired(self):
        score = Score((self.score.notes[0],), self.score.notes[0].end)
        q = probe.intervened(self.eng, score)
        summary = probe.summarize([q])
        json.dumps([q, summary], allow_nan=False)
        self.assertEqual(set(summary), set(NAMES))
        self.assertEqual(summary["effort"]["correct"], 1)
        self.assertLess(summary["pressure"]["median"]["crest_db"], 0.)
        with self.assertRaises(ValueError):
            probe.features(np.zeros(4000))
