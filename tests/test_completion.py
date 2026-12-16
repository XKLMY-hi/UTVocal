from contextlib import redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from experiments import cv_completion
from utvocal import completion as cv, loose
from utvocal.__main__ import main
from utvocal.dsp import HOP, SR
from utvocal.expression import Expression
from utvocal.phrase import PhraseRenderer
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score, layout
from utvocal.v2 import EditableCodec, FORMAT, ModelConfig
from utvocal.voicebank import MissingAlias, scan


def codec(root, mode="material"):
    path = root/"model.pt"
    if not path.exists():
        cfg = ModelConfig(width=32, depth=1, encoder_depth=1, synthesis="anchored")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(213)
            model = EditableCodec(cfg).state_dict()
        torch.save(dict(format=FORMAT, step=0, model=model, provenance=dict(recipe=dict(model=asdict(cfg)))), path)
    return V2Codec(path, mode=mode)


class CompletionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bank = self.root/"test"
        self.bank.mkdir()
        self.cache = self.root/"cache"
        self.note = Note("カ", 60, 0, SR//2)
        self.score = Score((self.note,), self.note.end)
        self.oto = self.bank/"oto.ini"
        rng = np.random.default_rng(842)
        for name, rate in (("ko", 44100), ("a", SR), ("ki", SR), ("ma", SR)):
            sf.write(self.bank/(name+".wav"), .04*rng.standard_normal(rate//3), rate)
        self.lines = "ko.wav=こ,0,90,0,45,5\na.wav=あ,0,60,0,25,0\n"
        self.oto.write_text(self.lines, encoding="utf8")

    def test_opt_in_exact_alias_wins_and_no_recursive_dependency(self):
        report = scan(self.bank)
        with self.assertRaises(MissingAlias):
            layout(self.score, report)
        unit, = layout(self.score, report, complete_cv=True)
        self.assertEqual([e["alias"] for e in unit.entry["completion"]], ["こ", "あ"])
        self.assertEqual(unit.start, -2160)
        self.assertEqual(len(list(cv.describe([unit]))), 1)
        for token in ("?か", "a か", "ka", "きゃ", "ふ", "ん", "う", "か強"):
            with self.assertRaises(MissingAlias):
                cv.Completer()(report, replace(self.note, lyric=token), None)
        self.assertEqual(report, scan(self.bank))
        extra = "ki.wav=か,0,90,0,30,0\n"
        self.oto.write_text(self.lines+extra, encoding="utf8")
        direct = scan(self.bank)
        self.assertEqual(layout(self.score, direct, complete_cv=True), layout(self.score, direct))
        self.oto.write_text(self.lines+extra*2, encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            layout(self.score, scan(self.bank), complete_cv=True)

    def test_layer_and_connected_vcv(self):
        (self.bank/"prefix.map").write_text("C4\tP\t_L\n", encoding="utf8")
        with self.assertRaises(MissingAlias):
            layout(self.score, scan(self.bank), complete_cv=True)
        self.oto.write_text(self.lines+"ki.wav=Pa き_L,0,200,0,120,30\n"
                            "ko.wav=P- こ_L,0,90,0,50,0\nma.wav=P- ま_L,0,75,0,35,5\n", encoding="utf8")
        report = scan(self.bank)
        free, = layout(self.score, report, complete_cv=True)
        self.assertEqual(free.entry["completion"][0]["alias"], "P- こ_L")
        prev = Note("あ", 60, 0, 2400)
        note = replace(self.note, start=prev.end)
        _, u = layout(Score((prev, note), note.end), report, complete_cv=True)
        self.assertEqual([e["alias"] for e in u.entry["completion"]], ["Pa き_L", "P- ま_L"])
        self.assertEqual(u.start, 1200)
        self.assertEqual(u.entry["splice"][2], round(.075*SR))

    def test_ambiguous_phonetic_evidence_or_bad_points(self):
        for data in (self.lines+"ko.wav=さ,0,90,0,45,5\n",
                     self.lines+"a.wav=え,0,60,0,25,0\n",
                     self.lines+"ki.wav=こ,0,90,0,45,5\n",
                     self.lines.replace("45,5", "0,0"), self.lines.replace("25,0", "260,0"),
                     self.lines.replace("45,5", "45,70"), self.lines.replace("a.wav", "ko.wav")):
            self.oto.write_text(data, encoding="utf8")
            with self.assertRaises(MissingAlias):
                layout(self.score, scan(self.bank), complete_cv=True)

    def test_preserve_prefix_and_tail(self):
        item = layout(self.score, scan(self.bank), complete_cv=True)[0].entry
        _, pre, start, fade = item["splice"]
        x = np.linspace(0., .3, SR//3, dtype=np.float32)
        y = x[::-1]
        z = cv.splice(item, x, y)
        np.testing.assert_array_equal(z[:pre+1], x[:pre+1])
        np.testing.assert_array_equal(z[pre+fade-1:], y[start+fade-1:])
        same = cv.splice(item, np.ones_like(x), np.ones_like(x[:-1]))
        np.testing.assert_allclose(same, 1.)
        with self.assertRaisesRegex(ValueError, "Identical audio"):
            cv.splice(item, x, x.copy())
        with self.assertRaises(ValueError):
            cv.splice(item, x[:pre], y)
        with self.assertRaises(ValueError):
            cv.splice(item, x, y[:, None])

    def test_two_hashes_and_timing_invalidate_inferred_packet(self):
        model = codec(self.root)
        def prepare():
            renderer = PhraseRenderer(self.bank, model, self.cache)
            phrase = renderer.prepare(self.score, complete_cv=True)
            self.assertEqual(len(renderer.files), 2)
            return renderer, phrase
        renderer, p = prepare()
        y = renderer.render(p)
        self.assertEqual(len(y), self.score.samples+2160)
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(y, renderer.render(p, p.pitch+1200))
        expression = Expression.compile(self.score, p.lead, {"effort": .6})
        self.assertFalse(np.array_equal(y, renderer.render(p, expression=expression)))
        with patch.object(model, "encode", side_effect=AssertionError):
            warm, q = prepare()
            self.assertEqual(warm.cache_hits, 1)
            np.testing.assert_array_equal(warm.render(q), y)
        for name in ("ko", "a"):
            sf.write(self.bank/(name+".wav"), .2*np.sin(.3*np.arange(SR//3)), SR, subtype="FLOAT")
            if name == "ko":
                self.assertEqual(prepare()[0].cache_hits, 0)
            else:
                with self.assertRaisesRegex(ValueError, "Identical"):
                    prepare()
        sf.write(self.bank/"a.wav", .3*np.cos(.3*np.arange(SR//3)), SR)
        self.assertEqual(prepare()[0].cache_hits, 0)
        self.oto.write_text(self.lines.replace("25,0", "30,0"), encoding="utf8")
        self.assertEqual(prepare()[0].cache_hits, 0)
        self.oto.write_text(self.lines.replace("45,5", "50,5"), encoding="utf8")
        self.assertEqual(prepare()[0].cache_hits, 0)
        self.assertEqual(len(list(self.cache.glob("*.npz"))), 5)

    def test_material_loose_anchor_needs_manual_edit(self):
        table = loose.build(self.bank, japanese=True, material=True)
        table["clips"] = [c for c in table["clips"] if c["wav"] in ("ko.wav", "a.wav")]
        path = self.root/"map.json"
        path.write_text(json.dumps(table), encoding="utf8")
        with self.assertRaises(MissingAlias):
            layout(self.score, loose.read(self.bank, path), complete_cv=True)
        attack = next(c for c in table["clips"] if c["wav"] == "ko.wav")
        attack["anchor_sample"] = attack["start_sample"]+1800
        path.write_text(json.dumps(table), encoding="utf8")
        eng = PhraseRenderer(self.bank, codec(self.root), self.cache, sample_index=path)
        sf.write(self.bank/"a.wav", np.zeros(SR//3), SR)
        with self.assertRaisesRegex(ValueError, "changed"):
            eng.prepare(self.score, complete_cv=True)

    def test_plan_and_render_cli(self):
        codec(self.root, "auto")
        score = self.root/"one.ust"
        score.write_text("[#0000]\nLength=480\nNoteNum=60\nLyric=か\n", encoding="utf8")
        plan, out = self.root/"pitch.json", self.root/"render.wav"
        paths = [str(self.bank), str(score)]
        info = StringIO()
        with redirect_stdout(info):
            main(["plan", *paths, str(plan), "--complete-cv"])
            main(["render", *paths, str(out), "--checkpoint", str(self.root/"model.pt"),
                  "--pitch", str(plan), "--complete-cv"])
        self.assertEqual(info.getvalue().count("uses attack"), 2)
        self.assertEqual(sf.info(out).frames, self.score.samples+2160)
        self.assertEqual(len(json.loads(plan.read_text())), sf.info(out).frames//HOP)

    def test_synthetic_material_benchmark(self):
        root = self.root/"fixture"
        cv_completion.make_bank(root, "rattle", 0)
        engine = PhraseRenderer(root, codec(self.root))
        cases = list(cv_completion.panel(engine, key="rattle", prefix="", suffix="", midi=62,
                                         rows="kmn", texture="rattle"))
        self.assertEqual(len(cases), 15)
        for case in cases:
            self.assertNotEqual(case["attack"], case["label"])
            self.assertEqual(case["attack"][0], case["label"][0])
            self.assertEqual(case["body"], case["label"][1])
            self.assertEqual(tuple(case["systems"]), cv_completion.SYSTEMS)
        summary = cv_completion.summarize(cases)
        self.assertEqual(summary["all"]["n"], 15)
        json.dumps(summary, allow_nan=False)
        self.assertFalse(cv_completion.classify(np.zeros(1), {"a":0., "b":0.}, "a")[0])
        with self.assertRaises(ValueError):
            cv_completion.descriptor(np.zeros(200), 2)
        with self.assertRaises(ValueError):
            cv_completion.descriptor(np.full(SR, np.nan), 2)
