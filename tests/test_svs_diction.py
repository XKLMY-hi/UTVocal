"""Normalized phone attacks are inferred, gain-relative and independent of edited F0."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments import fit_diction as fit
from utvocal import acoustic as am,analysis_v2 as ac,articulation as art
from utvocal.dsp import HOP,SR
from utvocal.svs import checks,diction as d,fixture,syllables,training


class Diction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.items = (art.Mora(40*HOP,150*HOP,62,"m","i"),art.Mora(150*HOP,SR,67,"k","a"))
        cls.marks = np.array([[26,40],[132,150]])*HOP
        cls.plan = am.design(cls.items,cls.marks,SR+15*HOP)
        z = np.zeros((len(cls.plan.on),am.OUT))
        z[:,0] = -.5
        z[:,1] = 1.
        cls.controls = am.controls(z,cls.plan)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_alignment_and_guarded_fit(self):
        a,b = d.events(self.items,self.marks)
        self.assertFalse(a.connected)
        self.assertTrue(b.connected)
        for m in (a,b):
            np.testing.assert_allclose(m.positions(m.times()),np.arange(d.SIZE))
        with self.assertRaises(ValueError):
            list(fit.collect(None,"valid",warp=True))
        y = fit.observe(b,self.controls,True)
        self.assertEqual(y.shape,(d.SIZE,d.C))
        x = self.controls.copy()
        x[:,ac.LEVEL] += .1
        x[:,ac.BANDS] += .1
        np.testing.assert_allclose(fit.observe(b,x,True),y,atol=1.e-6)
        r = fit.Sample("nit","valid",b,y)
        with self.assertRaises(ValueError):
            fit.Data([r],"cpu").draw(np.random.default_rng(1),5)
        with self.assertRaises(ValueError):
            fit.Data([r,replace(r,role="train")],"cpu")

    def test_render_is_local_and_preserves_pitch(self):
        rows = list(d.events(self.items,self.marks))
        curves = np.stack([fit.observe(r,self.controls,False) for r in rows])
        curves[...,0] = -.5
        curves[...,1] = .8
        output = d.join(self.controls,self.plan,rows,curves,1.)
        np.testing.assert_array_equal(output[~self.plan.on,:2],self.controls[~self.plan.on,:2])
        np.testing.assert_array_equal(output[75:119],self.controls[75:119])
        self.assertLess(output[30,ac.LEVEL],self.controls[30,ac.LEVEL])
        np.testing.assert_allclose(np.exp(output[:,ac.BANDS]*10.).sum(1),
                                   np.exp(output[:,ac.LEVEL]*10.),rtol=4.e-6,atol=1.e-10)
        alt = replace(self.plan,pitch=self.plan.pitch+100.)
        updated = d.join(self.controls,alt,rows,curves,1.)
        keep = np.arange(ac.CHANNELS)!=ac.PITCH
        np.testing.assert_array_equal(output[:,keep],updated[:,keep])
        self.assertEqual(updated[30,ac.PITCH],alt.pitch[30])
        np.testing.assert_array_equal(self.controls,d.join(self.controls,self.plan,rows,curves,0.))
        curves[0,0,0] = np.nan
        with self.assertRaises(ValueError):
            d.join(self.controls,self.plan,rows,curves,1.)

    def test_compact_legato_clock(self):
        items = (art.Mora(0,32*HOP,60,"","o"),art.Mora(32*HOP,90*HOP,61,"k","a"),
                 art.Mora(120*HOP,180*HOP,65,"m","e"))
        marks = np.array([[0,0],[16,32],[101,120]])*HOP
        shorter = syllables.shorten(items,marks)
        np.testing.assert_array_equal(shorter[:,1],marks[:,1])
        np.testing.assert_array_equal(shorter[[0,2]],marks[[0,2]])
        self.assertGreater(shorter[1,0],marks[1,0])
        self.assertGreaterEqual(shorter[1,1]-shorter[1,0],.55*16*HOP)
        np.testing.assert_array_equal(syllables.shorten(items,shorter),shorter)
        np.testing.assert_array_equal(syllables.shorten(self.items,self.marks),self.marks)

    def test_vowel_color_preserves_voicing_and_gain(self):
        from utvocal.joint import sequence
        script = sequence.proposed(self.items,self.marks,SR+15*HOP)
        changed = self.controls.copy()
        changed[:,ac.ENV.start] -= .2
        changed[:,ac.LEVEL] -= .05
        changed[:,ac.BANDS] -= .05
        out = syllables.color(self.controls,changed,script)
        np.testing.assert_array_equal(out[:,:2],changed[:,:2])
        np.testing.assert_array_equal(out[~script.vowels,ac.ENV],changed[~script.vowels,ac.ENV])
        np.testing.assert_allclose(out[script.vowels,ac.ENV],self.controls[script.vowels,ac.ENV],atol=1.e-6)
        np.testing.assert_allclose(np.exp(out[:,ac.BANDS]*10.).sum(1),
                                   np.exp(out[:,ac.LEVEL]*10.),rtol=5.e-6,atol=1.e-10)

    def test_consonant_weights_only_roundtrip(self):
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            fixture.build(root/"corpus")
            store = training.load_corpus(root/"corpus",checks.recipe("fixture"),controls_only=True)
            args = fit.parser().parse_args(["--out",str(root/"diction"),"--width","32","--depth","1",
                              "--metric",".02","--align","--teacher-steps","2","--steps","4","--interval","2"])
            try:
                with redirect_stdout(io.StringIO()):
                    fit.run(args,store)
            finally:
                store.features._mmap.close()
            state,info = d.selected(args.out,.75)
            net = d.checked(info,state,info)
            with self.assertRaises(ValueError):
                d.checked(info,state,dict(info,data="mismatch"))
            with self.assertRaises(ValueError):
                d.checked(dict(info,amount=True),state,info)
            out = d.apply(net,self.controls,self.items,self.marks,self.plan,.75)
            self.assertTrue(np.isfinite(out).all())
            self.assertFalse(np.array_equal(out,self.controls))
            t,x = (torch.from_numpy(a) for a in d.inputs(list(d.events(self.items,self.marks))))
            y = net(t,x)
            x[:,2] += .8
            torch.testing.assert_close(y,net(t,x),rtol=0.,atol=0.)
            path = args.out/d.NAME
            path.write_bytes(path.read_bytes()+b"changed")
            with self.assertRaises(ValueError):
                d.selected(args.out,.75)
