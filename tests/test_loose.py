import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from utvocal import loose
from utvocal.__main__ import main
from utvocal.score import layout,read_ust
from utvocal.voicebank import resolve_entry
from experiments.cv_audit import compare_index


class LooseSamples(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bank = self.root/"WAV"
        self.bank.mkdir()
        self.path = self.root/"sample-index.json"
        sr = 44100
        self.signal = np.zeros(sr)
        t = np.arange(sr)/sr
        self.signal[4410:8820] = np.random.default_rng(134).normal(size=4410)*.025
        self.signal[8820:35280] = np.sin(2*np.pi*220*t[8820:35280])*.21
        sf.write(self.bank/"shi.wav",self.signal,sr)
        (self.bank/"oto.ini").write_text("shi.wav=wrong,1,1,1,1,1",encoding="utf8")
        (self.bank/"prefix.map").write_text("C4\twrong\twrong\n",encoding="utf8")

    def test_independent_of_settings_and_usable_for_planning(self):
        with patch("utvocal.voicebank._lines",side_effect=AssertionError("Must not read settings")):
            main(["loose",str(self.bank),str(self.path),"--japanese"])
            report = loose.read(self.bank,self.path)
            self.assertFalse(report["prefix_map"])
            entry = resolve_entry(report,"し","C4")
            self.assertEqual(entry["source"],"loose")
            self.assertAlmostEqual(entry["offset_ms"],85.,delta=15.)
            self.assertAlmostEqual(entry["offset_ms"]+entry["preutterance_ms"],200.,delta=20.)
            self.assertLess(entry["end_sample"],38000)
            self.assertGreater(entry["end_sample"],35280)
            self.assertEqual({p.name for p in self.bank.iterdir()},{"shi.wav","oto.ini","prefix.map"})
            score = self.root/"test.ust"
            score.write_text("[#0000]\nLyric=し\nNoteNum=60\nLength=480\n",encoding="utf8")
            plan = self.root/"plan.json"
            main(["plan",str(self.bank),str(score),str(plan),"--sample-index",str(self.path),"--flat"])
            u, = layout(read_ust(score),report)
            pitch = json.loads(plan.read_text(encoding="utf8"))
            self.assertEqual(len(pitch),(24000-u.start+239)//240)
            self.assertEqual(set(pitch),{-900.})
        with self.assertRaises(FileExistsError):
            loose.save(self.bank,self.path)
        with self.assertRaises(ValueError):
            loose.save(self.bank,self.bank/"index.json")

    def test_literal_material_and_duplicate_resolution(self):
        sf.write(self.bank/"し.wav",self.signal,44100)
        sf.write(self.bank/"rest.wav",np.zeros(1000),44100)
        report = loose.build(self.bank,material=True)
        self.assertEqual({r["alias"] for r in report["clips"]},{"shi","し"})
        self.assertEqual(len(report["diagnostics"]),1)
        self.assertIsNone(report["clips"][0]["voiced_hz"])
        result = loose.save(self.bank,self.path,japanese=True)
        self.assertEqual(len(result["diagnostics"]),2)
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            resolve_entry(loose.read(self.bank,self.path),"し")
        result["clips"][0]["alias"] = "second"
        edit = self.root/"edited.json"
        edit.write_text(json.dumps(result),encoding="utf8")
        bank = loose.read(self.bank,edit)
        self.assertEqual(resolve_entry(bank,"second")["wav"],result["clips"][0]["wav"])
        self.assertFalse(bank["duplicate_aliases"])

    def test_landmark_and_source_integrity(self):
        doc = loose.save(self.bank,self.path,japanese=True)
        clip = doc["clips"][0]
        self.assertAlmostEqual(clip["voiced_hz"],220.,delta=1.)
        for key,wrong in (("wav","../leak.wav"),("start_sample",-1),("end_sample",44101),
                          ("overlap_samples",-10),("anchor_sample",True),("anchor_sample",44100),
                          ("fixed_end_sample",0),("alias",""),("sha256","changed")):
            row = dict(clip,**{key:wrong})
            edit = self.root/"edit.json"
            edit.write_text(json.dumps(dict(doc,clips=[row])),encoding="utf8")
            with self.assertRaises(ValueError):
                loose.read(self.bank,edit)
        sf.write(self.bank/"shi.wav",self.signal*.5,44100)
        with self.assertRaisesRegex(ValueError,"changed"):
            loose.read(self.bank,self.path)

    def test_equal_audio_never_becomes_a_matching_query(self):
        sf.write(self.bank/"o.wav",self.signal*.9,44100)
        sf.write(self.bank/"wo.wav",self.signal*.9,44100)
        loose.save(self.bank,self.path,japanese=True)
        report = loose.read(self.bank,self.path)
        match = compare_index(report,report)
        self.assertEqual(len(match["cases"]),2)
        self.assertEqual(match["duplicate_of"],{"を":"お"})
        self.assertEqual(match["summary"]["anchor"]["maximum"],0.)

    def test_mora_names_and_uncertain_anchors(self):
        for filename,expected in (("ホ.wav","ほ"),("KYA.wav","きゃ"),("A.wav","あ"),
                                  ("ko_C4.wav","ko_C4"),("fx.wav","fx"),("ゆ.wav","ゆ")):
            self.assertEqual(loose.name_of(filename,True)[0],expected)
            self.assertEqual(loose.name_of(filename,False)[0],Path(filename).stem)
        impulse = np.zeros(4800,"f")
        impulse[1200] = .8
        val = loose.timing(impulse,48000,len(impulse))
        self.assertIn("short",val["flags"])
        self.assertIn("uncertain_vowel",val["flags"])
        with self.assertRaises(ValueError):
            loose.timing(np.zeros(4000),48000,4000)
        with self.assertRaises(ValueError):
            loose.name_of("bad\nname.wav",True)

    def test_continuous_sonorant_and_two_separate_regions(self):
        t = np.arange(48000)/48000
        x = .32*np.sin(2*np.pi*277*t)
        blind = loose.timing(x,48000,len(x))
        estimate = loose.timing(x,48000,len(x),alias="ま")
        self.assertEqual(blind["anchor_sample"],0)
        self.assertGreater(estimate["anchor_sample"],blind["anchor_sample"])
        self.assertIn("early_voicing",estimate["flags"])
        x[10000:22000] = 0.
        self.assertIn("multiple_regions",loose.timing(x,48000,len(x))["flags"])

    def test_invalid_clock_or_foreign_material_flag(self):
        for args in ((0,1),(48000,0),(1,-1)):
            with self.assertRaises(ValueError):
                loose.timing(self.signal,*args)
        data = loose.save(self.bank,self.path,material=True)
        data["material"] = 1
        self.path.write_text(json.dumps(data),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"index"):
            loose.read(self.bank,self.path)
