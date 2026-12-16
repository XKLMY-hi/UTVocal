from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from utvocal import analysis_v2 as ac
from utvocal.__main__ import main
from utvocal.joint import recovery
from utvocal.v2 import EditableCodec, FORMAT, ModelConfig


class MotionRecovery(unittest.TestCase):
    def test_stretched_peak_offset_and_edit_invariance(self):
        p = torch.rand((1,41,ac.CHANNELS),generator=torch.Generator().manual_seed(432))
        p[...,ac.STRENGTH] = p[...,ac.ACTIVE] = 1.
        p[...,ac.ENV] = -p[...,ac.ENV]-.15
        p[:,10,ac.STRENGTH] = 0.
        p[...,ac.PITCH] = -900.
        q = recovery.Recovered.enhanced(p)
        self.assertTrue(torch.equal(q[:,5:16],p[:,5:16]))
        self.assertLess(float(abs(q-p).max())*recovery.deblur.DB,4.00002)
        torch.testing.assert_close(q[...,ac.ENV].amax(-1),p[...,ac.ENV].amax(-1),atol=1.e-6,rtol=0.)
        p[...,ac.PITCH] += 1200.
        self.assertTrue(torch.equal(q[...,ac.ENV],recovery.Recovered.enhanced(p)[...,ac.ENV]))
        with self.assertRaises(ValueError):
            recovery.enable(None)

    def test_cli_render_only_uses_standard_pitched_units(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            codec = folder/"decoder.pt"
            config = ModelConfig(width=32,depth=1,encoder_depth=1,synthesis="anchored",tokens_per_block=4)
            torch.save(dict(format=FORMAT,step=0,model=EditableCodec(config).state_dict(),
                            provenance=dict(recipe=dict(model=asdict(config),analysis=ac.REFINED))),codec)
            bank = folder/"bank"
            bank.mkdir()
            t = np.arange(48000)/48000.
            wave = .22*np.sin(2*np.pi*220*t)+.09*np.cos(2*np.pi*880*t)*(1.+.6*np.sin(2*np.pi*16*t))
            sf.write(bank/"v.wav",wave,48000)
            (bank/"oto.ini").write_text("v.wav=あ,0,90,-760,0,0\n",encoding="utf8")
            score = folder/"a.ust"
            score.write_text("[#0000]\nLyric=あ\nNoteNum=57\nLength=480\n[#TRACKEND]\n",encoding="utf8")
            cache = folder/"private"
            args = ["render",str(bank),str(score)]
            flags = ["--checkpoint",str(codec),"--flat","--cache",str(cache)]
            a,b = folder/"base.wav",folder/"detail.wav"
            with patch("builtins.print"):
                main([*args,str(a),*flags])
                main([*args,str(b),*flags,"--recover-motion"])
            x,sx = sf.read(a)
            y,sy = sf.read(b)
            self.assertEqual((len(x),sx),(len(y),sy))
            self.assertGreater(abs(y-x).max(),1.e-5)
            for other in (["--mode","material"],["--high-grid","project"]):
                with patch("sys.stderr"),self.assertRaises(SystemExit):
                    main([*args,str(folder/"invalid.wav"),*flags,*other,"--recover-motion"])
