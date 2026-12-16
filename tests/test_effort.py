from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import effort_pairs as ep, effort_wave as ew, fit_effort as fit, calibrate_effort as cal
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.joint import sequence as seq, effort as ef
from utvocal.joint.recordings import Phone


def model():
    table = np.zeros(ef.SHAPE)
    table[...,:ef.N] = np.linspace(-.1,.1,ef.N)
    table[...,ef.N:] = np.linspace(-.1,.1,ef.BANDS)
    table[1]*=.5
    return ef.Model(table,{"test":True})


def pairs(names):
    result = []
    for name in names:
        for task in ep.sd.TASKS:
            for v in range(ef.tr.K):
                base = np.zeros(ep.sd.WIDTH)
                base[v] = .6
                strong = base.copy()
                strong[:ef.N]+=np.linspace(-.07,.07,ef.N)
                key = f"{name}-{task}-{v}"
                a,b = ep.Point(key+"p",0,63.,base),ep.Point(key+"f",0,63.,strong)
                result.append(ep.Pair(name,v,63,task,a,b))
    return result


class Effort(unittest.TestCase):
    def test_file_pair_requires_identical_key_and_speed(self):
        def make(direction,key="c",speed="slow",v="a",actual="a"):
            d = speed+"_"+direction
            return ep.key(dict(style=d,task="scales",vowel=v,family="vocalset/male5",
                               id=f"vocalset/FULL/male5/scales/{d}/m5_scales_{key}_{d}_{actual}.wav"))
        self.assertEqual(make("piano")[0],make("forte")[0])
        self.assertNotEqual(make("piano")[0],make("forte",key="f")[0])
        self.assertNotEqual(make("piano")[0],make("forte",speed="fast")[0])
        self.assertIsNone(make("forte",actual="i"))
        self.assertIsNone(make("piano",key="unknown"))

    def test_match_preserves_pitch_and_power_and_ignores_unvoiced(self):
        rng = np.random.default_rng(1234)
        x = np.zeros((5,48,ac.CHANNELS),np.float32)
        x[...,ac.STRENGTH] = x[...,ac.ACTIVE] = 1.
        x[:,:4,ac.STRENGTH]=.25
        x[:,22,ac.ACTIVE]=0.
        x[...,ac.BANDS]=rng.uniform(-1.,-.2,(5,48,12))
        mask = x[...,ac.ACTIVE]*(x[...,ac.STRENGTH]>=.9)>0.
        y = ew.contrast(model(),x,np.arange(60,65),np.arange(5),np.ones(5),"both")
        self.assertGreater(np.max(abs(y[mask]-x[mask])),.01)
        np.testing.assert_array_equal(y[~mask],x[~mask])
        np.testing.assert_array_equal(y[...,ac.BANDS.stop-3:],x[...,ac.BANDS.stop-3:])
        def power(p):
            return np.exp(10*p[...,ac.BANDS]).sum(-1)
        np.testing.assert_allclose(power(y),power(x),atol=2.e-7,rtol=1.e-6)
        x[...,ac.PITCH]+=1200.
        z = ew.contrast(model(),x,np.arange(60,65),np.arange(5),np.ones(5),"both")
        np.testing.assert_array_equal(z[...,:ac.PITCH],y[...,:ac.PITCH])
        np.testing.assert_array_equal(z[...,ac.PITCH],x[...,ac.PITCH])

    def test_edit_affects_only_the_intended_vowel(self):
        tokens = [Phone(s,a*HOP,b*HOP) for s,a,b in (("k",0,7),("a",7,36),("i",36,57),("_",57,92))]
        script = seq.encode(tokens,[60]*4,92)
        x = np.zeros((92,ac.CHANNELS),np.float32)
        x[:,ac.STRENGTH]=x[:,ac.ACTIVE]=1.
        curve = np.zeros(92)
        curve[:36]=1.
        m = model()
        p = m.apply(x,script,curve)
        np.testing.assert_array_equal(p[:7],x[:7])
        np.testing.assert_array_equal(p[36:],x[36:])
        np.testing.assert_array_equal(m.apply(x,script,np.zeros(92)),x)
        q = m.apply(x,script,-curve)
        u = ef.tr.zero_gain(p[:,ac.ENV]-q[:,ac.ENV])
        np.testing.assert_allclose(u[19],m.at(60,0)[:ef.N],atol=1.e-7)
        self.assertLess(abs(u[7]).max(),abs(u[19]).max())
        with self.assertRaises(ValueError):
            m.apply(x,script,curve*1.5)
        with self.assertRaises(ValueError):
            m.apply(x,script,curve[:-1])

    def test_training_only_and_counterpart_templates(self):
        rows = pairs(["male1","male2"])
        table = fit.fit(rows,"joint")
        self.assertLess(fit.audit(rows,table)["env"],1.e-6)
        self.assertNotEqual(fit.crossfit(rows)[0],"none")
        with self.assertRaises(ValueError):
            fit.fit(pairs(["female6"]),"shared")
        c = ew.Cases.from_pairs(rows)
        g = ew.templates(c)
        self.assertEqual(len(g[0]),len(c.source))
        self.assertEqual(len(g[1]),len(c.source))
        label,person = ew.distances(c.other[:,:ef.N],np.ones(len(c.source),bool),c,g)
        np.testing.assert_array_equal(label,1.)
        np.testing.assert_array_equal(person,.5)
        # Other performances must come from different tasks.
        one = ew.Cases.from_pairs([p for p in rows if p.task==ep.sd.TASKS[0]])
        self.assertEqual(ew.templates(one),({},{}))

    def test_roundtrip_validation_and_interpolation(self):
        m = model()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.json"
            m.save(path)
            n = ef.Model.load(path)
            np.testing.assert_array_equal(n.table,m.table)
            self.assertFalse(n.table.flags.writeable)
            with self.assertRaises(FileExistsError):
                m.save(path)
        np.testing.assert_allclose(m.at(43.5,2),.75*m.at(42,2))
        np.testing.assert_array_equal(m.at(0,2),m.at(42,2))
        np.testing.assert_array_equal(m.at(127,2),m.at(84,2))
        with self.assertRaises(ValueError):
            m.at(54,-1)
        with self.assertRaises(ValueError):
            ef.Model(m.table*10.,{})
        self.assertEqual(cal.variant(m,"both/0.5")[0],"both")
        with self.assertRaises(ValueError):
            cal.variant(m,"both/0.4")
