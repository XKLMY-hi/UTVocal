from collections import Counter
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments import aligned_cache as cache, audit_aligned, performance_data
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR
from utvocal.joint import acv, nit, pjs
from utvocal.joint.recordings import Phone, Note, Recording, decode, htk, partition


def piece():
    tone = .45*np.sin(2*np.pi*220*np.arange(SR)/SR)
    return Recording("nit", "one", "one", "train", "5"*64, SR, tone.astype("f4"),
                     (Phone("k", 0, 3000), Phone("a", 3000, SR)),
                     (Note(0, 2400, None), Note(2400, SR, 57)), "written", {})


def midi(events=bytes.fromhex("00 90 3c 40 87 40 3c 00")):
    def track(x):
        x += bytes.fromhex("00 ff 2f 00")
        return b"MTrk"+len(x).to_bytes(4, "big")+x
    return (bytes.fromhex("4d546864 00000006 0001 0002 03c0")+
            track(bytes.fromhex("00 ff 51 03 07 a1 20"))+track(events))


XML = b"""<score><divisions>4</divisions><sound tempo="120"/>
<note><rest/><duration>4</duration></note>
<note><pitch><step>C</step><octave>4</octave></pitch>
<duration>2</duration><lyric><text>a</text></lyric></note>
<note><pitch><step>C</step><octave>4</octave></pitch>
<duration>2</duration></note></score>"""


class AlignedSources(unittest.TestCase):
    def test_clocks_and_types(self):
        row = piece()
        row.check()
        self.assertEqual(row.samples, SR)
        self.assertNotEqual(row.phones[1].start, row.notes[1].start)
        for fields in [dict(audio=row.audio*0), dict(audio=row.audio.astype("f8")), dict(clock="absent"),
                       dict(key="../one"), dict(notes=()), dict(phones=(Phone("a", 1, SR),)),
                       dict(notes=(Note(0, 8000, 55), Note(6000, SR, 54)))]:
            with self.assertRaises(ValueError):
                replace(row, **fields).check()
        self.assertEqual(htk(["0 1500000 k", "1500000 10000000 a"])[1].start, 7200)
        with self.assertRaises(ValueError):
            htk(["0 1500000 k", "1500001 10000000 a"])
        with self.assertRaises(ValueError):
            Note(0, SR, np.nan)
        stream = io.BytesIO()
        sf.write(stream, row.audio, SR, subtype="PCM_24", format="WAV")
        np.testing.assert_allclose(decode(stream.getvalue(), SR, "PCM_24"), row.audio, atol=2e-7)
        with self.assertRaises(ValueError):
            decode(stream.getvalue(), 44100, "PCM_24")

    def test_song_splits_and_permitted_sources(self):
        self.assertEqual(nit.SPLIT, {k:part for part, ids in performance_data.split().items() for k in ids})
        self.assertEqual(Counter(pjs.SPLIT.values()), dict(train=70, valid=15, test=15))
        self.assertEqual({pjs.SPLIT[k] for k in pjs.RELATED}, {"train"})
        self.assertEqual(acv.SPLIT, partition(tuple(reversed(acv.SONGS)), 4, 4))
        with self.assertRaises(ValueError):
            partition(["a", "a", "b"], 1, 1)
        for name in ("utau", "jsut", "kodoku", "../nit"):
            with self.assertRaises(ValueError):
                cache.module(name)

    def test_independent_midi_clock_ties_and_running_status(self):
        notes, lyrics, info = pjs.score("pjs001", midi(), XML)
        self.assertEqual(notes, (Note(0, SR//2, 60),))
        self.assertEqual(lyrics, ("a",))
        self.assertEqual(info["xml_offset_ticks"], -960)
        self.assertTrue(info["xml_equal"])
        altered = XML.replace(b">C<", b">D<")
        self.assertEqual(pjs.score("pjs001", midi(), altered)[:2], (notes, None))
        for data in [midi()[:-2], midi()+b"x", midi(b"\x00\x80\x3c\x00"),
                     midi(b"\x00\x90\x3c\x40"), midi(b"\x81\x81\x81\x81")]:
            with self.assertRaises(ValueError):
                pjs.sequence(data)

    def test_only_known_polyphony_is_repaired(self):
        duplicate = midi(bytes.fromhex("00 90 3c 40 00 3c 40 87 40 3c 00 00 3c 00"))
        overlap = midi(bytes.fromhex("00 90 3c 40 83 60 3c 40 83 60 3c 00 00 3c 00"))
        self.assertEqual(pjs.score("pjs033", duplicate, XML)[0], (Note(0, 24000, 60),))
        self.assertEqual(pjs.score("pjs038", overlap, XML)[0],
                         (Note(0, 12000, 60), Note(12000, 24000, 60)))
        with self.assertRaises(ValueError):
            pjs.score("pjs001", duplicate, XML)
        with self.assertRaises(ValueError):
            pjs.score("pjs033", overlap, XML)

    def test_derived_notes_include_rests_and_keep_independent_rounding(self):
        ds = dict(ph_num="2 1", ph_dur=".1 .4 .5", ph_seq="k a i", offset=0.,
                  note_seq="C#4-21 rest A4+9", note_slur="0 1 0",
                  note_glide="none none none", note_dur=".4 .105 .495")
        lab = ["0 1000000 k", "1000000 5000000 a", "5000000 10000000 i"]
        phones, notes, info = acv.timing("x", ds, lab)
        self.assertEqual(info["rest_links"], 1)
        self.assertEqual(phones[-1].start, 24000)
        self.assertEqual(notes[1], Note(19200, 24240, None, True))
        self.assertAlmostEqual(notes[0].midi, 60.79)
        self.assertAlmostEqual(info["max_drift_ms"], 5.)
        for fields in [dict(ph_seq="k e i"), dict(ph_dur=".15 .35 .5"), dict(note_slur="1 0 0"),
                       dict(note_dur=".4 .15 .45"), dict(note_glide="none none"), dict(offset=.5)]:
            with self.assertRaises(ValueError):
                acv.timing("x", ds | fields, lab)
        with self.assertRaises(ValueError):
            acv.parse_pitch("A4-120")
        self.assertEqual(list(acv.members(b'[{"x":1}]\n[{"x":3}]', ["a", "b"])),
                         [("a", {"x":1}), ("b", {"x":3})])

    def test_private_cache_roundtrip_and_tampering(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(cache.SIZE, nit=1), \
                patch.object(nit, "SPLIT", {"one":"train"}):
            out = Path(folder)/"cohort"
            report = cache.build("nit", [piece()], out)
            self.assertEqual(report["train"], dict(clips=1, seconds=1.))
            (target,) = cache.read(out, "nit", "train")
            self.assertEqual(target.frames.shape, (200, ac.CHANNELS))
            self.assertEqual(target.phones, piece().phones)
            self.assertEqual(target.notes, piece().notes)
            self.assertAlmostEqual(float(np.nanmedian(target.f0)), -1200, delta=10.)
            self.assertIn("pitch", audit_aligned.training_coverage(target))
            self.assertNotIn("pitch", audit_aligned.training_coverage(replace(target, clock="derived")))
            with self.assertRaises(ValueError):
                audit_aligned.training_coverage(replace(target, split="valid"))
            self.assertTrue(set(audit_aligned.acoustic_windows(target)))
            self.assertFalse(list(audit_aligned.acoustic_windows(replace(target, frames=target.frames-10))))
            self.assertEqual(list(cache.read(out, "nit", "valid")), [])
            with self.assertRaises(FileExistsError):
                cache.build("nit", [piece()], out)
            with self.assertRaises(ValueError):
                replace(target, periodic=target.periodic*0+1.1).check()
            with (out/"one.npz").open("ab") as f:
                f.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                list(cache.read(out, "nit", "train"))
            meta = json.loads((out/"index.json").read_text(encoding="utf8"))
            for field, value in [("split", "test"), ("clock", "derived")]:
                with self.assertRaisesRegex(ValueError, "integrity"):
                    cache.validate("nit", {"one":meta["rows"]["one"] | {field:value}})
            meta["code"] = {}
            (out/"index.json").write_text(json.dumps(meta), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "stale"):
                cache.manifest(out, "nit")

    def test_overlap_screen_counts_strings_not_occurrences(self):
        pairs = audit_aligned.repeated({"a":"ababab", "b":"abab", "c":"caca"}, 3)
        self.assertEqual(pairs, [dict(first="a", second="b", matches=2)])
