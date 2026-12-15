import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from utvocal.voicebank import resolve_entry, scan


class VoicebankTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "声库"
        self.bank = self.root / "D4"
        self.bank.mkdir(parents=True)
        sf.write(self.bank / "あ.wav", np.zeros(44100), 44100)

    def test_vcv_and_prefix(self):
        (self.root / "prefix.map").write_bytes("D4\t\t_D4\nF#4\t強\t\n".encode("cp932"))
        (self.bank / "oto.ini").write_bytes(
            "あ.wav=a か_D4,100,20,-500,15,-10\nあ.wav=あ,200,15,100,10,0".encode("cp932"))
        report = scan(self.root)
        self.assertEqual(report["diagnostics"], [])
        self.assertEqual(report["prefix_map"]["D4"]["suffix"], "_D4")
        self.assertEqual(report["prefix_map"]["F#4"]["prefix"], "強")
        left, right = report["entries"]
        self.assertEqual(left["alias"], "a か_D4")
        self.assertEqual(left["overlap_ms"], -10)
        self.assertEqual((left["start_sample"], left["end_sample"]), (4410, 26460))
        self.assertEqual((right["start_sample"], right["end_sample"]), (8820, 39690))
        self.assertEqual(resolve_entry(report, "a か", "d4"), left)
        self.assertEqual(resolve_entry(report, "あ", "D4"), right)
        with self.assertRaisesRegex(ValueError, "Missing alias"):
            resolve_entry(report, "い")

    def test_declared_charset_blank_fields_and_duplicates(self):
        (self.bank / "oto.ini").write_text(
            "#Charset: UTF-8\nあ.wav=,1.5,,,,\nあ.wav=あ,,,,,", encoding="utf-8")
        report = scan(self.root, encoding="cp932")
        self.assertEqual(report["duplicate_aliases"], {"あ": [0, 1]})
        self.assertEqual(report["entries"][0]["start_sample"], 66)
        self.assertEqual(report["entries"][1]["end_sample"], 44100)
        with self.assertRaisesRegex(ValueError, "Ambiguous alias"):
            resolve_entry(report, "あ")

    def test_invalid_lines_isolated(self):
        (self.bank / "oto.ini").write_text(
            "bad line\nmissing.wav=a\n../../out.wav=foreign\nあ.wav=a,nan\n"
            "あ.wav=a,10,,995\nあ.wav=a,50,20,-50,25,0", encoding="utf-8-sig")
        report = scan(self.root)
        self.assertEqual([r["line"] for r in report["diagnostics"]], [1, 2, 3, 4, 5])
        self.assertEqual(len(report["entries"]), 1)
        self.assertEqual(report["entries"][0]["line"], 6)

    def test_loose_samples_and_broken_audio(self):
        (self.root / "broken.wav").write_bytes(b"broken")
        report = scan(self.root)
        self.assertEqual(len(report["diagnostics"]), 1)
        self.assertEqual(report["entries"][0]["alias"], "あ")
        self.assertEqual(report["entries"][0]["source"], "filename")

    def test_repeated_vcv_aliases_reuse_only_this_scans_paths(self):
        names = [f"あ.wav=a x{i},0,0,0,0,0" for i in range(80)]
        (self.bank / "oto.ini").write_text("\n".join(names),encoding="utf8")
        unrelated = self.bank/"unrelated.txt"
        unrelated.write_text("ignored")
        original = Path.resolve
        calls = []
        def traced(path,*args,**kwargs):
            calls.append(path.name)
            return original(path,*args,**kwargs)
        with patch.object(Path,"resolve",traced):
            report = scan(self.root)
        self.assertEqual(len(report["entries"]),80)
        self.assertEqual(calls.count("あ.wav"),1)
        self.assertNotIn(unrelated.name,calls)
        self.assertEqual(report["entries"][-1]["end_sample"],44100)
        sf.write(self.bank/"あ.wav",np.zeros(3000),44100)
        self.assertEqual(scan(self.root)["entries"][-1]["end_sample"],3000)
