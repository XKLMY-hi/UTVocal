from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from experiments import nucleus_support as ns
from tests.test_joint_render import files
from tests.test_nucleus_support import layer
from tests.test_tract import field
from utvocal import voicebank
from utvocal.__main__ import main
from utvocal.joint import nuclei, onset_import, profile, scaling


class NucleiTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.bank = self.root/"bank"
        self.bank.mkdir()
        t = np.arange(24000)/48000.
        for j,name in enumerate(["ka","ku","kya","next","a"]):
            f = 233.+j*2
            x = .19*np.sin(2*np.pi*f*t)+.04*np.sin(4*np.pi*f*t)
            sf.write(self.bank/(name+".wav"),x,48000)
        (self.bank/"oto.ini").write_text("ka.wav=- か_G4,0,150,-450,80,20\n"
                                         "ku.wav=く_G4,0,150,-450,80,20\n"
                                         "kya.wav=- きゃ_G4,0,150,-450,80,20\n"
                                         "next.wav=a し_G4,0,150,-450,80,20\n"
                                         "a.wav=- あ_G4,0,150,-450,80,20\n",encoding="utf8")
        self.report = voicebank.scan(self.bank)

    def test_only_isolated_aliases_and_requested_vowels(self):
        v,cv,log = nuclei.collect(self.bank,self.report,["_G4"])
        self.assertEqual(len(v),1)
        self.assertCountEqual([r.vowel for r in cv],["a","u","a"])
        self.assertEqual(log[0]["used"],dict(a=2,u=1))
        a,b,_ = nuclei.collect(self.bank,self.report,["_G4"],vowels="u",isolated=False)
        self.assertEqual(a,())
        self.assertEqual(tuple(r.vowel for r in b),("u",))
        with self.assertRaisesRegex(ValueError,"No stable"):
            nuclei.collect(self.bank,self.report,["_G4"],vowels="i")
        with self.assertRaises(ValueError):
            nuclei.collect(self.bank,dict(self.report,material=True),["_G4"])

    def test_shared_waveforms_are_excluded_before_measurement(self):
        entries = {e["alias"]:e for e in self.report["entries"]}
        entries["- か_G4"]["wav"]="ku.wav"
        _,cv,info = nuclei.collect(self.bank,self.report,["_G4"])
        self.assertEqual(len(cv),1)
        self.assertEqual(info[0]["skipped"]["shared_source"],2)
        entries["- きゃ_G4"]["wav"]="a.wav"
        with self.assertRaisesRegex(ValueError,"shared_source"):
            nuclei.collect(self.bank,self.report,["_G4"])
        entries["- きゃ_G4"]["wav"]="../elsewhere.wav"
        with self.assertRaisesRegex(ValueError,"inside"):
            nuclei.collect(self.bank,self.report,["_G4"])

    def test_standalone_alias_never_masquerades_as_independent_cv(self):
        report = dict(self.report)
        report["entries"] = [e for e in self.report["entries"] if e["alias"]=="- あ_G4"]
        report["entries"].append(dict(report["entries"][0],alias="- わ_G4"))
        with self.assertRaisesRegex(ValueError,"shared_source"):
            nuclei.collect(self.bank,report,["_G4"],isolated=False)
        with self.assertRaisesRegex(ValueError,"shared_source"):
            onset_import.collect(self.bank,report,suffix="_G4")

    def test_disjoint_experiment_and_import_are_identical(self):
        f = field()
        est = scaling.Estimator(f,scaling.Atlas.from_field(f,"c"*64))
        a,b,_ = ns.partitions(layer(),"gzbp","i")
        expected = ns.choices(est,"a"*64,a,b)
        for mode in nuclei.MODES:
            out = nuclei.calibrate(est,"a"*64,a,b,mode)
            self.assertEqual(out.coverage,expected[mode].coverage)
            np.testing.assert_array_equal(out.code,expected[mode].code)
        with self.assertRaisesRegex(ValueError,"inventory"):
            nuclei.calibrate(est,"a"*64,a[1:],b,"balanced")

    def test_cli_can_create_a_voice_without_any_standalone_vowels(self):
        _,f,_,_ = files(self.root)
        atlas = self.root/"atlas.json"
        atlas_model = scaling.Atlas.from_field(nuclei.tr.Field.load(f)[0],"c"*64)
        atlas_model.save(atlas)
        dest = self.root/"voice.json"
        args = ["joint-profile",str(self.bank),str(dest),"--suffix","_G4","--vowels","u",
                "--field",str(f),"--cv-pool","syllables"]
        with patch("sys.stderr"),self.assertRaises(SystemExit):
            main(args)
        with patch("builtins.print"):
            main(args+["--atlas",str(atlas)])
        self.assertEqual(profile.Profile.load(dest).coverage,(0,0,1,0,0))
        self.assertNotIn(".wav",dest.read_text())
        with patch("sys.stderr"),self.assertRaises(SystemExit):
            main(args+["--atlas",str(atlas)])
