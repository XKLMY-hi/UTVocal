import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from tests.test_joint_render import files
from utvocal import analysis_v2 as ac, voicebank
from utvocal.__main__ import main
from utvocal.dsp import SR,HOP
from utvocal.joint import modulation as mod, voice_pitch as vp, render
from utvocal.score import Note,Unit,read_ust


def oscillator(t,hz,depth=35.):
    return depth*np.sin(2*np.pi*hz*t+.5)


def unit(first,last):
    return Unit(Note("あ",60,first,last),{},first,last,0,0)


class ModulationTests(unittest.TestCase):
    def test_curve_is_register_and_linear_trend_invariant(self):
        t = np.arange(128)*.005
        for hz in (5.,5.75,7.25):
            sample = oscillator(t,hz)-1200.+102.*t-75*t*t
            note = mod.measure(sample)
            self.assertAlmostEqual(note.rate,hz)
            self.assertAlmostEqual(note.depth,35.)
            self.assertAlmostEqual(mod.measure(sample+2400.).depth,35.)
        self.assertEqual(mod.measure(t*211-15*t*t),mod.Oscillation(0.,0.))
        self.assertIsNone(mod.measure(np.r_[np.zeros(65),np.ones(63)*1200.]))
        with self.assertRaises(ValueError):
            mod.measure(np.full(128,np.nan))

    def test_short_weak_and_incomplete_references_abstain(self):
        frames = np.zeros((240,ac.CHANNELS))
        frames[:, ac.ACTIVE] = frames[:,ac.STRENGTH] = 1.
        frames[:, ac.PITCH] = -1500.
        frames[4:18,ac.PITCH] -= 48.
        fps = np.arange(len(frames))*.005
        frames[70:,ac.PITCH] += oscillator(fps[70:],6.)
        got = mod.extract(frames,0,240*HOP)
        self.assertEqual(got.attack,-48.)
        self.assertAlmostEqual(got.motion.rate,6.)
        self.assertAlmostEqual(got.motion.depth,35.)
        self.assertIsNone(mod.extract(frames,0,90*HOP).motion)
        frames[160,ac.ACTIVE] = 0.
        self.assertIsNone(mod.extract(frames,0,240*HOP).motion)
        off = mod.Style.from_evidence([got,got])
        self.assertEqual((off.attack,off.depth,off.rate),(0.,0.,0.))
        yes = mod.Style.from_evidence([got]*3)
        self.assertEqual((yes.attack,yes.attack_count,yes.periodic_count),(-48.,3,3))

    def test_leave_rests_connected_notes_and_neutral_proposals_exact(self):
        units = [unit(0,SR),unit(SR,SR+SR//2),unit(SR*2,SR*3)]
        x = np.full(620,300.,"f")
        style = mod.Style(5,-70.,5,5,5.75,45.)
        y = style.apply(x,units,20*HOP,onset=True,sustain=False)
        self.assertTrue((y[25:35] == 265.).all())
        np.testing.assert_array_equal(y[220:420],x[220:420])
        np.testing.assert_array_equal(y[:20],x[:20])
        z = style.apply(x,units,20*HOP)
        self.assertAlmostEqual(float(np.mean(z[20:220])),300.,places=4)
        np.testing.assert_array_equal(z[220:420],x[220:420])
        np.testing.assert_array_equal(x,np.full(620,300.,"f"))
        off = mod.Style.from_evidence([])
        np.testing.assert_array_equal(off.apply(x,units,20*HOP,onset=True),x)
        with self.assertRaises(ValueError):
            style.apply(x,units,21*HOP)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_real_wave_import_rejects_duplicate_votes(self):
        bank = self.root/"bank"
        bank.mkdir()
        t = np.arange(SR*2)/SR
        rows = []
        for i,v in enumerate("あいうえお"):
            idx = min(i,3)
            f = (220.+idx*25.)*np.exp2(oscillator(t,5.75)/1200)
            signal = .16*np.sin(2*np.pi*np.cumsum(f)/SR)
            sf.write(bank/(v+".wav"),signal,SR)
            rows.append(f"{v}.wav=- {v}_G4,0,150,20,20,0")
        (bank/"oto.ini").write_text("\n".join(rows),encoding="utf-8-sig")
        profile = self.root/"pitch.json"
        with patch("builtins.print"):
            main(["pitch-profile",str(bank),str(profile),"--suffix","_G4"])
        style = mod.Style.load(profile)
        self.assertEqual(style.periodic_count,4)
        self.assertEqual(style.attack_count,4)
        self.assertAlmostEqual(style.rate,5.75,delta=.125)
        self.assertAlmostEqual(style.depth,35.,delta=6.)
        self.assertNotIn(".wav",profile.read_text())
        with self.assertRaises(ValueError):
            vp.observe(bank,dict(voicebank.scan(bank),material=True))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main(["pitch-profile",str(bank),str(bank/"profile.json")])

    def test_no_double_application_or_hidden_reprediction(self):
        model, field, timing, tuner = files(self.root)
        score = self.root/"score.ust"
        score.write_text("[#0000]\nLyric=か\nNoteNum=60\nLength=1440\n[#TRACKEND]\n",encoding="utf8")
        engine = render.Engine(model,field,timing,tuner)
        pitch = self.root/"profile.json"
        mod.Style(4, -45., 7, 6, 5.5, 22.).save(pitch)
        doc = self.root/"preview.json"
        args = ["score-plan",str(score),str(doc),"--timing",str(timing),"--tuner",str(tuner)]
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            main([*args,"--pitch-detail","both"])
        with patch("builtins.print"):
            main([*args,"--pitch-detail","both","--pitch-profile",str(pitch)])
        song = read_ust(score)
        proposal = vp.Proposal.load(pitch, "both")
        state = json.loads(doc.read_text())
        self.assertEqual(state,proposal.preview(engine.preview(song),song))
        with self.assertRaises(ValueError):
            proposal.preview(state,song)
        manual = np.full(len(state["cents_from_A4"]),-680.,dtype="f")
        state["cents_from_A4"] = manual.tolist()
        with patch.object(engine, "preview", side_effect=AssertionError("Retriggered prediction")):
            actual = engine.prepare(song,state)
        np.testing.assert_array_equal(actual.plan.pitch,manual)

    def test_reject_malformed_private_data(self):
        for values in [(True,0,0,0,0,0),(5,999.,0,0,0,0),(1,0.,2,3,6.,30.),
                       (3,0.,3,3,7.,float("nan")),(3,0.,3,3,0.,11.)]:
            with self.assertRaises(ValueError):
                mod.Style(*values)
