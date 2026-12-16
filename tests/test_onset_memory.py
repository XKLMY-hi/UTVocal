import dataclasses
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import onset_memory as study
from utvocal import acoustic as am, analysis_v2 as ac, performance
from utvocal.articulation import Mora
from utvocal.dsp import HOP
from utvocal.joint import onsets as mem


def example():
    # Three moras, the middle one is connected, with a short preroll.
    items = (Mora(0,80*HOP,63,"k","a"),Mora(80*HOP,140*HOP,64,"k","e"),
             Mora(180*HOP,260*HOP,65,"k","o"))
    marks = np.array([[-16,0],[64,80],[164,180]])*HOP
    p = am.design(items,marks,260*HOP,lead=16*HOP)
    raw = np.zeros((len(p.on),am.OUT),np.float32)
    raw[:,0] = -.55
    raw[:,1] = .8
    raw[:,mem.ENV] = np.linspace(-.5,0,mem.ENV.stop-2)
    raw[:,mem.BANDS] = np.linspace(-.7,0,mem.BANDS.stop-mem.BANDS.start)
    raw[:,mem.FLAT] = .3
    return performance.Prediction("dummy",p,am.controls(raw,p),*performance.segments(items,marks))


def donor():
    z = np.zeros((mem.KNOTS,am.OUT),np.float32)
    z[:,0] = np.linspace(-1.0,-.07,mem.KNOTS)
    z[:,mem.BANDS] = np.linspace(-.25,-.7,mem.BANDS.stop-mem.BANDS.start)
    z[:,mem.FLAT] = .1
    return z


class OnsetMemory(unittest.TestCase):
    def setUp(self):
        self.base = example()
        self.data = [("k",v,str(i),donor()) for i,v in enumerate("uo")]
        self.memory = mem.Memory.build(self.data)

    def test_missing_row_and_neutral_are_identity(self):
        self.assertIs(self.memory.apply(self.base,0.),self.base)
        d = mem.Memory((dataclasses.replace(self.memory.rows[0],initial="ky"),))
        self.assertIs(d.apply(self.base,1.),self.base)
        for x in (-.1,1.1,float("nan"),True):
            with self.assertRaises(ValueError):
                self.memory.apply(self.base,x)

    def test_protect_other_notes_and_vowels(self):
        for mode in ("level","spectrum","full"):
            edited = self.memory.apply(self.base,.8,mode)
            np.testing.assert_array_equal(study.checks(self.base,edited),[True,False,True])
            p = edited.controls
            np.testing.assert_array_equal(self.base.controls[17:164],p[17:164])
            np.testing.assert_allclose(np.exp(p[:,ac.BANDS]*10).sum(1),np.exp(p[:,0]*10),rtol=3.e-6)
            np.testing.assert_allclose(p[1:,ac.ONSET],np.maximum(np.diff(
                p[:,ac.BANDS],axis=0),0).mean(-1),atol=2.e-6)
            if mode=="spectrum":
                np.testing.assert_array_equal(p[:,[ac.LEVEL,ac.STRENGTH,ac.ACTIVE,ac.PITCH]],
                                              self.base.controls[:,[ac.LEVEL,ac.STRENGTH,ac.ACTIVE,ac.PITCH]])

    def test_pitch_edits_commute(self):
        a = self.memory.apply(self.base,.8)
        pitch = self.base.plan.pitch+1200.
        b = self.memory.apply(self.base.with_pitch(pitch),.8)
        np.testing.assert_array_equal(a.with_pitch(pitch).controls,b.controls)
        np.testing.assert_array_equal(np.delete(a.controls,ac.PITCH,1),np.delete(b.controls,ac.PITCH,1))

    def test_measured_pitch_and_gain_absent(self):
        obs = self.base.controls[:mem.CENTER*2].copy()
        x = mem.compact(obs,16.)
        self.assertIsNotNone(x)
        obs[:,ac.PITCH] += 1200.
        obs[:,ac.LEVEL] += .2
        obs[:,ac.BANDS] += .2
        np.testing.assert_allclose(x,mem.compact(obs,16.),atol=2.e-7)
        self.assertIsNone(mem.compact(obs,1.))
        self.assertIsNone(mem.measure(np.zeros(24000),4*HOP))
        self.assertIsNone(mem.measure(np.ones(2000),6*HOP))
        self.assertIsNotNone(mem.measure(.1*np.sin(2*np.pi*240*np.arange(24000)/48000),6000))
        with self.assertRaises(ValueError):
            mem.measure(np.ones((24000,2)),4*HOP)

    def test_coverage_order_reuse_and_rejection(self):
        p = self.memory.rows[0]
        self.assertFalse(p.trajectory.flags.writeable)
        self.assertEqual(p.evidence,"uo")
        for bad in ([],self.data+self.data,self.data+[("n","u","0",donor())],
                    self.data+[("k","u","7",donor())],[("k","i","bad",np.ones((2,3)))],
                    [("k","i","j",donor()*np.nan)]):
            with self.assertRaises(ValueError):
                mem.Memory.build(bad)
        for key in ("ka","","br","xx"):
            with self.assertRaises(ValueError):
                dataclasses.replace(p,initial=key)
        with self.assertRaises(ValueError):
            dataclasses.replace(p,evidence="ii")

    def test_round_trip_keeps_only_aggregate(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"test.json"
            self.memory.save(path)
            back = mem.Memory.load(path)
            with self.assertRaises(FileExistsError):
                back.save(path)
            np.testing.assert_array_equal(self.memory.apply(self.base,.55).controls,back.apply(self.base,.55).controls)
            doc = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(set(doc["rows"][0]),{"initial","trajectory","evidence"})
            doc["rows"] *= 2
            path.write_text(json.dumps(doc),encoding="utf8")
            with self.assertRaises(ValueError):
                mem.Memory.load(path)
