import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from tests.test_joint_render import files
from utvocal import analysis_v2 as ac, bridge, loose, resident, voicebank
from utvocal.__main__ import main
from utvocal.joint import onset_import as collect, onsets
from utvocal.provenance import sha256
from utvocal.score import read_ust
from utvocal.v2 import EditableCodec, ModelConfig, FORMAT


class OnsetImport(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.bank = self.root/"test"
        self.bank.mkdir()
        self.path = self.root/"heads.json"
        sr = 48000
        t = np.arange(sr)/sr
        for k,seed in (("ku",19),("ko",20)):
            x = np.zeros(sr)
            x[4800:9600] = np.random.default_rng(seed).normal(size=4800)*.025
            x[9600:36960] = np.sin(2*np.pi*220*t[9600:36960])*.21
            sf.write(self.bank/(k+".wav"),x,sr)
        (self.bank/"oto.ini").write_text("ku.wav=- く_G4,100,180,-600,100,10\n"
                                          "ko.wav=- こ_G4,100,180,-600,100,10\n",encoding="utf8")

    def test_threshold_and_file_coverage(self):
        report = voicebank.scan(self.bank)
        v,unused = collect.collect(self.bank,report,suffix="_G4")
        self.assertEqual(len(v.rows),1)
        self.assertEqual(v.rows[0].evidence,"uo")
        # The inventory now includes てゅ, しぇ, ちぇ and じぇ. Only く and こ
        # have entries in this layer, covering two of 115 consonant syllables.
        self.assertEqual(unused["absent"],113)
        report["entries"][1]["wav"] = report["entries"][0]["wav"]
        with self.assertRaisesRegex(ValueError,"shared_source"):
            collect.collect(self.bank,report,suffix="_G4")
        for arg in (dict(vowels="uu"),dict(vowels=""),dict(note="G4",suffix="_G4")):
            with self.assertRaises(ValueError):
                collect.collect(self.bank,report,**arg)
        with self.assertRaises(ValueError):
            collect.collect(self.bank,dict(report,material=True))
        report["entries"][0]["wav"] = "../outside.wav"
        with self.assertRaisesRegex(ValueError,"inside"):
            collect.collect(self.bank,report,suffix="_G4")

    def test_loose_oto_agree_and_private_paths(self):
        index = self.root/"samples.json"
        loose.save(self.bank,index,japanese=True)
        with patch("builtins.print"),patch("sys.stderr"):
            main(["onset-profile",str(self.bank),str(self.path),"--sample-index",str(index),"--vowels","o"])
            self.assertEqual(onsets.Memory.load(self.path).rows[0].evidence,"o")
            self.assertNotIn("ko.wav",self.path.read_text())
            with self.assertRaises(SystemExit):
                main(["onset-profile",str(self.bank),str(self.bank/"private.json"),"--suffix","_G4"])
        self.assertFalse((self.bank/"private.json").exists())
        v = collect.load([self.path],.3)[0]
        self.assertEqual(v.info,dict(strength=.3,profile=sha256(self.path)))
        for paths,strength,count in (([self.path],.4,2),([],0,1),([self.path],float("nan"),1)):
            with self.assertRaises(ValueError):
                collect.load(paths,strength,count=count)

    def test_worker_and_offline_share_the_same_isolated_change(self):
        model,field,timing,tuner = map(str,files(self.root))
        score = self.root/"short.ust"
        score.write_text("[#0000]\nLyric=か\nNoteNum=63\nLength=480\n[#TRACKEND]\n",encoding="utf8")
        codec = self.root/"codec.pt"
        config = ModelConfig(width=32,depth=1,encoder_depth=1,synthesis="anchored",tokens_per_block=4)
        torch.save(dict(format=FORMAT,step=0,model=EditableCodec(config).state_dict(),
                        provenance=dict(recipe=dict(model=asdict(config),analysis=ac.REFINED))),codec)
        params = ["--timing",timing,"--tuner",tuner,"--joint-model",model,
                  "--field",field,"--device","cpu","--checkpoint",str(codec)]
        extra = ["--onset-profile",str(self.path),"--onset-strength","0.75"]
        f = self.root/"summary.json"
        with patch("builtins.print"):
            main(["onset-profile",str(self.bank),str(self.path),"--suffix","_G4"])
            self.bank.rename(self.root/"offline")
            main(["score-render",str(score),str(f),*params,*extra])
        detail = json.loads(f.read_text())
        self.assertEqual(detail["onset_profile"],dict(profile=sha256(self.path),strength=.75))
        parser = argparse.ArgumentParser()
        resident.arguments(parser)
        plain = resident.Session(parser.parse_args(params))
        private = resident.Session(parser.parse_args(params+extra))
        self.assertEqual(private.info["onset_profiles"],[detail["onset_profile"]])
        request = dict(score=bridge.serialize(read_ust(score)))
        a,b = [o.dispatch("preview",request)[0] for o in (plain,private)]
        self.assertEqual(a,b)
        x,y = [o.dispatch("render",dict(request,plan=b["plan"]))[1] for o in (plain,private)]
        self.assertEqual(len(y),detail["samples"])
        self.assertGreater(abs(y-x).max(),1.e-4)
        self.assertAlmostEqual(float(np.max(abs(y))),detail["peak"],places=5)
        self.assertAlmostEqual(float(np.sqrt((y*y).mean())),detail["rms"],places=5)
