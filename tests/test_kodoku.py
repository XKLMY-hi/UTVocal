import unittest
from dataclasses import replace
from pathlib import Path

from experiments import kodoku_data as data
from utvocal import score
from utvocal.dsp import SR


class KodokuTests(unittest.TestCase):
    def test_specific_orthography_and_stop_markers(self):
        for lyric, symbols in (("’い", ("Edge", "i")), ("・え", ("GlottalStop", "e")),
                               ("ヴぁ", ("v", "a")), ("を", ("o",)), ("うぉ", ("w", "o")),
                               ("ふっ", ("f", "u", "cl")), ("っ", ("cl",))):
            self.assertEqual(data.expand(lyric), symbols)
        for lyric in ("・", "あい", "", "R"):
            with self.assertRaises(ValueError):
                data.expand(lyric)

    def test_exact_phones_and_separate_clocks(self):
        s = score.Score((score.Note("・い", 62, 0, 4800), score.Note("か", 64, 9600, 24000)), 30000)
        parts = ["0 200000 GlottalStop", "200000 1300000 I", "1300000 1700000 pau",
                 "1700000 2100000 k", "2100000 3750000 a", "3750000 5000000 pau"]
        labels = "\n".join(parts)
        (a, b), counts = data.pair(s, labels)
        self.assertEqual(a.nucleus, ("i", 960, 6240))
        self.assertEqual((b.start, b.onset, b.end), (9600, 8160, 24000))
        self.assertEqual(counts, dict(labels=6, nonrest=4, last_sound=18000, label_end=24000))
        self.assertEqual(data.Event(0, 1, 63, ("cl",), ((0, 2),)).nucleus, None)
        prefix = "5320 10000 pau\n"+labels.replace("0 200000 GlottalStop", "10000 200000 GlottalStop")
        self.assertEqual(data.pair(s, prefix)[0][0].onset, 48)
        with self.assertRaises(ValueError):
            data.pair(s, labels.replace("0 200000 GlottalStop", "5320 200000 GlottalStop"))
        for bad in (labels.replace(" k", " g"), labels.replace("1300000 1700000 pau", "1300000 1300000 pau"),
                    labels.replace("1700000 2100000", "1710000 2100000"), "\n".join(parts[:4]),
                    labels+"\n5000000 6000000 e"):
            with self.assertRaises(ValueError):
                data.pair(s, bad)
        with self.assertRaises(ValueError):
            data.pair(replace(s, notes=s.notes[:1]), labels)

    def test_long_label_inspection_does_not_relax_render_limit(self):
        lines = ["[#SETTING]", "Tempo=60", "[#0000]", "Length=57600", "NoteNum=64", "Lyric=き"]
        for n in (0, -1, 2.5, True, 60, 119):
            with self.assertRaises(ValueError):
                score.parse_ust(lines, max_seconds=n)
        with self.assertRaisesRegex(ValueError, "60 seconds"):
            score.parse_ust(lines)
        self.assertEqual(score.parse_ust(lines, max_seconds=120).samples, 120*SR)
        self.assertEqual(score.read_ust(Path("examples/sora.ust")).samples, 5*SR)
