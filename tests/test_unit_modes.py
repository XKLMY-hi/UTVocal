import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf
import torch

from tests.test_completion import codec
from utvocal import unit_modes as um
from utvocal.__main__ import main
from utvocal.dsp import SR
from utvocal.expression import Expression
from utvocal.phrase import PhraseRenderer
from utvocal.score import Note, Score, pitch_plan


class UnitModes(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bank = self.root/"bank"
        self.bank.mkdir()
        self.table = self.root/"policy.json"
        self.tone = .2*np.sin(np.arange(SR//2)*2*np.pi*244/SR)
        self.noise = np.random.default_rng(9).normal(0,.04,SR//2)
        sf.write(self.bank/"one.wav",self.tone,SR)
        sf.write(self.bank/"two.wav",self.noise,SR)
        self.lines = "one.wav=こ,0,90,0,45,0\none.wav=あ,0,90,0,45,0\ntwo.wav=い,0,45,0,0,0\n"
        (self.bank/"oto.ini").write_text(self.lines,encoding="utf8")
        self.rows = um.save(self.bank,self.table)
        self.score = Score((Note("こ",60,0,19200),Note("い",62,24000,43200),
                            Note("あ",65,48000,67200)),72000)

    def renderer(self):
        return um.Renderer(self.bank,codec(self.root,"auto"),codec(self.root),self.table,self.root/"cache")

    def test_physical_aliases_cache_and_controls(self):
        self.assertEqual([r["mode"] for r in self.rows],["pitched","material"])
        self.assertEqual(len(self.rows[0]["aliases"]),2)
        mix = self.renderer()
        s = mix.prepare(self.score,flat=True)
        self.assertIs(s.sources[0],s.sources[2])
        x = mix.render(s)
        start,stop = s.lead+24000,s.lead+43200
        pitched = mix.pitched.render(mix.pitched.prepare(self.score,flat=True))
        material = mix.material.render(mix.material.prepare(self.score,flat=True))
        np.testing.assert_array_equal(x[:start],pitched[:start])
        np.testing.assert_array_equal(x[start:stop],material[start:stop])
        np.testing.assert_array_equal(x[stop:],pitched[stop:])
        higher = mix.render(s,s.pitch+200)
        np.testing.assert_array_equal(x[start:stop],higher[start:stop])
        self.assertGreater(np.linalg.norm(higher[:start]-x[:start]),.1)
        exp = Expression.compile(self.score,s.lead,dict(tension=.9))
        with self.assertRaises(ValueError):
            mix.render(s,expression=exp)
        bright = mix.render(s,expression=exp,material_effects=True)
        self.assertGreater(np.linalg.norm(bright[start:stop]-x[start:stop]),.01)
        local = Expression.compile(self.score,s.lead,dict(tension=[[0.,1.],[200.,.5]]))
        np.testing.assert_array_equal(mix.render(s,expression=local)[start:],x[start:])
        fresh = self.renderer()
        np.testing.assert_array_equal(fresh.render(fresh.prepare(self.score,flat=True)),x)
        self.assertEqual(fresh.cache_hits,2)

    def test_pitch_input_is_tonal_only(self):
        mix = self.renderer()
        tuner = Mock()
        tuner.predict.side_effect = pitch_plan
        p = mix.prepare(self.score,tuner=tuner)
        voiced = p.units[0],p.units[2]
        tuner.predict.assert_called_once_with(voiced,self.score.samples,p.lead)
        np.testing.assert_array_equal(p.pitch,pitch_plan(voiced,self.score.samples,p.lead))
        percussion = Score((self.score.notes[1],),48000)
        with self.assertRaisesRegex(ValueError,"No pitched"):
            mix.prepare(percussion,tuner=tuner)
        drums = mix.prepare(percussion)
        self.assertEqual(len(mix.render(drums)),48000)
        with self.assertRaisesRegex(ValueError,"No pitched"):
            mix.render(drums,drums.pitch)

    def test_only_manual_decision_changes_are_admitted(self):
        doc = json.loads(self.table.read_text("utf8"))
        doc["units"][0]["mode"] = "material"
        self.table.write_text(json.dumps(doc),"utf8")
        r = self.renderer()
        self.assertEqual(len(r.render(r.prepare(self.score))),r.prepare(self.score).samples)
        for bad in ("none",1,None):
            doc["units"][0]["mode"] = bad
            self.table.write_text(json.dumps(doc),"utf8")
            with self.assertRaises(ValueError):
                self.renderer()
        doc["units"] = self.rows*2
        self.table.write_text(json.dumps(doc),"utf8")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.renderer()
        with self.assertRaises(ValueError):
            um.save(self.bank,self.bank/"unsafe.json")
        with self.assertRaises(FileExistsError):
            um.save(self.bank,self.table)

    def test_audio_changes_and_no_cross_mode_splice(self):
        first = self.renderer()
        first.prepare(self.score)
        items = first.report["entries"]
        with self.assertRaisesRegex(ValueError,"splice"):
            first.modes.route(dict(completion=(items[0],items[-1])))
        sf.write(self.bank/"one.wav",self.tone*.9,SR)
        with self.assertRaisesRegex(ValueError,"changed"):
            self.renderer().prepare(self.score)
        (self.bank/"oto.ini").write_text(self.lines.replace("こ","お"),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"alias"):
            self.renderer()

    def test_cli(self):
        ust = self.root/"test.ust"
        ust.write_text("[#SETTING]\nTempo=120\n[#0000]\nLength=480\nNoteNum=60\nLyric=こ\n"
                       "[#0001]\nLength=480\nNoteNum=69\nLyric=い\n[#TRACKEND]\n",encoding="utf8")
        out = self.root/"modes.json"
        main(["unit-modes",str(self.bank),str(out)])
        self.assertEqual(out.read_bytes(),self.table.read_bytes())
        common = [str(self.bank),str(ust),"--unit-modes",str(out)]
        pitch = self.root/"p.json"
        main(["plan",*common[:2],str(pitch),*common[2:]])
        codec(self.root)
        wave = self.root/"test.wav"
        main(["render",*common[:2],str(wave),*common[2:],"--pitch",str(pitch),
              "--checkpoint",str(self.root/"model.pt")])
        self.assertEqual(sf.info(wave).frames,SR+round(SR*.045))

    def test_invalid_and_short(self):
        self.assertTrue(um.estimate(np.zeros(612))["review"])
        self.assertEqual(um.estimate(np.zeros(SR))["mode"],"material")
        with self.assertRaises(ValueError):
            um.estimate(np.ones(4000)*np.nan)
