from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from utvocal.codec import Pilot
from utvocal.dsp import HOP, SR
from utvocal.harmonics import FORMAT, HarmonicHead
from utvocal.inference import LocalCodec
from utvocal.phrase import PhraseRenderer, time_map
from utvocal.provenance import sha256
from utvocal.score import Note, Score, layout, pitch_plan, read_ust, select
from utvocal.voicebank import MissingAlias


class ScoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "test.ust"

    def test_tempo_rest_and_encoding(self):
        self.path.write_bytes((
            "[#SETTING]\nTempo=120\n[#0000]\nLength=480\nLyric=R\n"
            "[#0001]\nLength=480\nLyric=あ\nNoteNum=60\nTempo=80\n"
            "[#0002]\nLength=240\nLyric=R\n[#TRACKEND]\n").encode("cp932"))
        score = read_ust(self.path)
        self.assertEqual(score.notes, (Note("あ", 60, 24000, 60000),))
        self.assertEqual(score.samples, 78000)
        self.assertEqual(read_ust(Path("examples/sora.ust")).samples, 5*SR)

    def test_bad_scores(self):
        base = "[#0000]\nLength=120\nNoteNum=61\nLyric=か\n"
        for data in ("", base+"Tempo=nan", base+"Tempo=0", base+"Length=0",
                     base+"NoteNum=-1", base+"Lyric=R", base+"[#NEXT]"):
            self.path.write_text(data, encoding="utf8")
            with self.assertRaises(ValueError):
                read_ust(self.path)

    def test_context_mapping_and_fallback(self):
        aliases = ["- か_C4", "a き_C4", "き", "か", "i か", "i か"]
        report = dict(prefix_map={"C4":dict(prefix="", suffix="_C4")},
                      entries=[dict(alias=a) for a in aliases])
        a, b = Note("か", 60, 0, 1200), Note("キ", 60, 1200, 2400)
        self.assertEqual(select(report, a, None)["alias"], "- か_C4")
        self.assertEqual(select(report, b, a)["alias"], "a き_C4")
        self.assertEqual(select(report, b, None)["alias"], "き")
        self.assertEqual(select(report, Note("?か", 60, 0, 1200), None)["alias"], "か")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            select(report, Note("か", 60, 2400, 3600), b)
        with self.assertRaises(MissingAlias):
            select(report, Note("う", 60, 0, 1200), None)

    def test_short_lead_and_mapping(self):
        score = Score((Note("a", 60, 0, 4800), Note("b", 62, 4800, 14400)), 14400)
        report = dict(prefix_map={}, entries=[
            dict(alias=a, preutterance_ms=200., overlap_ms=100., consonant_ms=260.)
            for a in "ab"])
        first, second = layout(score, report)
        self.assertEqual(first.start, -9600)
        self.assertEqual(second.start, 2400)
        self.assertEqual(first.end-second.start, second.fade_in)
        self.assertEqual(first.fade_out, second.fade_in)
        positions = time_map(second, 24000)
        self.assertTrue((np.diff(positions)>0).all())
        self.assertAlmostEqual(positions[10], 40.)
        pitch = pitch_plan((first, second), score.samples, 9600, flat=True)
        self.assertEqual(len(pitch), 100)
        np.testing.assert_array_equal(pitch[:60], -900)
        np.testing.assert_array_equal(pitch[60:], -700)


class PhraseTests(unittest.TestCase):
    def test_render_and_private_cache(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights, head_path = root/"base.pt", root/"head.pt"
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                torch.save({"model": Pilot().state_dict()}, weights)
                head = HarmonicHead()
                with torch.no_grad():
                    for p in head.parameters():
                        p.zero_()
                torch.save(dict(format=FORMAT, parent=sha256(weights), model=head.state_dict()), head_path)
            codec = LocalCodec(weights, pitch_head=head_path)
            bank = root/"bank"
            bank.mkdir()
            sf.write(bank/"a.wav", .3*np.sin(2*np.pi*250*np.arange(SR//3)/SR), SR)
            (bank/"oto.ini").write_text("a.wav=あ,0,75,0,25,5\n", encoding="utf8")
            score = Score((Note("あ", 60, 0, 24000), Note("あ", 63, 36000, 60013)), 72000)
            with self.assertRaises(ValueError):
                PhraseRenderer(bank, codec, bank/"cache")
            cache = root/"cache"
            renderer = PhraseRenderer(bank, codec, cache)
            phrase = renderer.prepare(score)
            self.assertEqual(len(list(cache.glob("*.npz"))), 1)
            self.assertEqual(phrase.lead, 1200)
            self.assertEqual(phrase.samples, 73200)
            actual = renderer.render(phrase)
            self.assertEqual(len(actual), 73200)
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_array_equal(actual[26000:35000], 0.)
            np.testing.assert_array_equal(actual[61213:], 0.)
            self.assertTrue(np.any(actual[:24000]))
            original = phrase.pitch.copy()
            edited = original.copy()
            edited[36000//HOP:] += 100
            changed = renderer.render(phrase, edited)
            np.testing.assert_array_equal(actual[:36000], changed[:36000])
            np.testing.assert_array_equal(phrase.pitch, original)
            self.assertFalse(np.array_equal(actual, changed))
            for curve in (edited[1:], np.full_like(edited, np.inf)):
                with self.assertRaises(ValueError):
                    renderer.render(phrase, curve)
            with patch.object(codec, "encode", side_effect=AssertionError):
                warm = PhraseRenderer(bank, codec, cache)
                loaded = warm.prepare(score)
                self.assertEqual(warm.cache_hits, 1)
                np.testing.assert_array_equal(actual, warm.render(loaded))
            sf.write(bank/"a.wav", .25*np.sin(2*np.pi*250*np.arange(SR//3)/SR), SR)
            cold = PhraseRenderer(bank, codec, cache)
            cold.prepare(score)
            self.assertEqual(cold.cache_hits, 0)
            self.assertEqual(len(list(cache.glob("*.npz"))), 2)
