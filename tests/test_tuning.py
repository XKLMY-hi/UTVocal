from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import prepare_pitch as prep, tune_pitch as trainer
from utvocal import tuning
from utvocal.dsp import HOP, SR
from utvocal.pretrain.nitech import KEYS, Phone
from utvocal.score import Note, Unit, pitch_plan


def items(offset=0):
    return tuple(Unit(Note(text,n+offset,a,b),{},a,b,0,0) for text,n,a,b in [
        ("あ",60,0,9000),("か",64,9000,24000),("め",65,30000,42500)])


class TuningTests(unittest.TestCase):
    def test_roles_and_annotation_clocks(self):
        plan = trainer.split()
        self.assertEqual([len(rows) for rows in plan.values()],[19,6,6])
        self.assertEqual(sorted(sum(plan.values(),[])),[x[-3:] for x in KEYS])
        raw = [Phone("pau",0,2400,0,2500,None), Phone("k",2400,3500,2500,9100,64),
               Phone("a",3500,8700,2500,9100,64), Phone("o",8700,12000,9100,12000,64)]
        np.testing.assert_array_equal(prep.notes(raw), [[2500,9100,64],[9100,12000,64]])
        np.testing.assert_array_equal(prep.onsets(raw), [3,0])
        changed = [replace(p,start=p.start+350,stop=p.stop+410) for p in raw]
        np.testing.assert_array_equal(prep.notes(changed),prep.notes(raw))
        np.testing.assert_array_equal(prep.onsets(changed),prep.onsets(raw))

    def test_label_mapping(self):
        labels = ("- ア_A3","?a み_歌","が","?i キ強","other")
        self.assertEqual([tuning.onset_class(x) for x in labels],list(range(5)))
        self.assertEqual(tuning.onset_class(""),4)

    def test_independent_meters_and_alignment(self):
        x = .15*np.sin(2*np.pi*np.arange(SR)*440/SR)
        a = prep.meters(x,chunk=7)
        b = prep.meters(x,chunk=1000)
        self.assertEqual(a.shape,(96,2))
        np.testing.assert_array_equal(a,b)
        self.assertLess(abs(a).max(),.25)
        grid = np.array([[0,SR//2,69],[SR//2,SR,69]])
        song = trainer.song("000",grid,a,SR,np.array([0,3]))
        self.assertEqual(len(song.target),96)
        pos = song.measure((np.arange(SR//HOP)+.5)*HOP)
        np.testing.assert_array_equal(pos,np.arange(96)*2*HOP+SR//40)

    def test_transposition_and_rest_isolation(self):
        rng = np.random.default_rng(177)
        matrix = rng.normal(0,.1,(tuning.CHANNELS,1)).astype("float32")
        t = tuning.Tuner(((matrix,np.array([.35],np.float32)),),{})
        a = t.predict(items(),SR,733)
        b = t.predict(items(5),SR,733)
        self.assertEqual(len(a),(SR+733+HOP-1)//HOP)
        np.testing.assert_allclose(b-a,500.,atol=.001)
        x,on = tuning.design(items(),SR,733)
        self.assertEqual(x.shape,(len(a),tuning.CHANNELS))
        self.assertFalse(x[~on].any())
        baseline = pitch_plan(items(),SR,733,vibrato=False)
        np.testing.assert_array_equal(a[~on],baseline[~on])
        self.assertLessEqual(abs(a-baseline).max(),tuning.LIMIT+.001)
        u = items()
        c = t.predict((u[0],u[1],replace(u[2], note=replace(u[2].note,midi=76))),SR,733)
        np.testing.assert_array_equal(c[:99],a[:99])

    def test_serialization_and_rejection(self):
        w = np.zeros((tuning.CHANNELS,1),np.float32)
        t = tuning.Tuner(((w,np.array([.52],np.float32)),),{"role":"test"})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"tuner.json"
            t.save(path)
            loaded = tuning.Tuner.load(path)
            np.testing.assert_array_equal(t.predict(items(),SR,0),loaded.predict(items(),SR,0))
            with self.assertRaises(FileExistsError):
                t.save(path)
            config = json.loads(path.read_text())
            for wrong in ([],dict(config,hop=1),dict(config,layers=[]),
                          dict(config,layers=[dict(weight=[[1]],bias=[0])] )):
                path.write_text(json.dumps(wrong))
                with self.assertRaises(ValueError):
                    tuning.Tuner.load(path)
        with self.assertRaises(ValueError):
            tuning.Tuner(((w,np.array([np.nan])),),{}).validate()
