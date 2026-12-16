import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from experiments import paired_original as case
from utvocal.dsp import HOP
from utvocal.joint.recordings import Phone


class OriginalComparison(unittest.TestCase):
    def transcribe(self, symbols, gap=0):
        n = len(symbols)*20
        phones = tuple(Phone(k,(j*20+(gap if j==1 else 0))*HOP,(j+1)*20*HOP)
                       for j,k in enumerate(symbols))
        midi = np.repeat(np.arange(len(symbols))+60,20)
        pitch = 100.*(midi-69)
        return case.transcribe(phones,SimpleNamespace(midi=midi),
                               SimpleNamespace(pitch=pitch,samples=n*HOP))

    def test_beat_is_nucleus_and_consonant_uses_previous_tail(self):
        s,pitch,info = self.transcribe(("k","a","s","i","i","N"))
        self.assertEqual([(n.lyric,n.midi) for n in s.notes],[("か",61),("し",63),("い",64),("ん",65)])
        pad = case.PAD
        self.assertEqual([n.start//HOP-pad for n in s.notes],[20,60,80,100])
        self.assertEqual([n.end//HOP-pad for n in s.notes],[60,80,100,120])
        self.assertEqual(info,dict(si=1,unused={},notes=4))
        self.assertEqual(s.samples,len(pitch)*HOP)
        np.testing.assert_array_equal(pitch[pad:-pad],np.repeat(np.arange(6)*100.-900.,20))
        self.assertTrue((pitch[:pad]==-900.).all() and (pitch[-pad:]==-400.).all())

    def test_rests_and_unmatched_consonants_prevent_link(self):
        s,_,info = self.transcribe(("a","cl","s","h","o","SP","AP","a"))
        self.assertEqual([n.lyric for n in s.notes],["あ","ほ","あ"])
        self.assertEqual(s.notes[1].start-s.notes[0].end,60*HOP)
        self.assertEqual(s.notes[2].start-s.notes[1].end,40*HOP)
        self.assertEqual(info["unused"],{"s":1,"cl":1,"SP":1,"AP":1})

    def test_timing_and_alphabet_are_checked(self):
        for parts,gap in [(("SP","a"),3),(("a","?"),0),(("a","s","N"),0),(("SP","AP"),0)]:
            with self.subTest(parts=parts),self.assertRaises(ValueError):
                self.transcribe(parts,gap)

    def test_wrong_executables_rejected_before_use(self):
        with TemporaryDirectory() as temp:
            exe,tool = [Path(temp)/name for name in ("resampler.exe","wavtool.exe")]
            exe.write_bytes(b"test")
            tool.write_bytes(b"test")
            with self.assertRaisesRegex(ValueError,"verified"):
                case.check_executables(exe,tool)

    def test_measure_requires_identical_grid(self):
        tab = dict(plan=SimpleNamespace(samples=100))
        for x in (np.ones(101),np.zeros(100),np.full(100,np.nan)):
            with self.assertRaisesRegex(ValueError,"waveform"):
                case.measure(x,tab)
