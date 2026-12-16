"""Musical endings must not alter another syllable or follow hand-edited F0."""
import unittest

import numpy as np
import torch

from experiments import fit_ending as study
from utvocal import analysis_v2 as ac,articulation as art
from utvocal.dsp import SR,HOP
from utvocal.svs import balance,ending as en,precision,wave


class PhraseEnding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.sim = study.Simulator(wave.Generator(wave.FilterConfig(32,1,1)).eval().requires_grad_(False))
        t = np.arange(study.T*HOP)/SR
        cls.y = (.14*np.sin(2.*np.pi*262.*t)+.01*np.random.default_rng(361).normal(size=len(t))).astype("float32")
        cls.p = ac.analyze(cls.y,version=ac.REFINED)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def setUp(self):
        self.items = (art.Mora(0,48*HOP,69,"k","a"),art.Mora(48*HOP,128*HOP,66,"","i"),
                      art.Mora(190*HOP,203*HOP,57,"s","e"))
        self.marks = np.array([[-8*HOP,HOP],[48*HOP,48*HOP],[182*HOP,191*HOP]])

    def test_delimited_sustain_and_continuous_knots(self):
        events = list(en.windows(self.items,self.marks))
        self.assertEqual([e.index for e in events],[1])
        e, = events
        self.assertEqual(e.features.shape,(en.INPUTS,))
        times = np.array([e.end-e.span*z for z in (2.,1.,2/3,1/3,1.e-9,0.,-.1)])
        np.testing.assert_allclose(e.basis(times)[2:5],np.eye(3),atol=1.e-6)
        np.testing.assert_array_equal(e.basis(times)[[0,1,5,6]],0.)
        early = self.marks.copy()
        early[2,0] = e.end+HOP
        self.assertEqual(list(en.windows(self.items,early)),[])
        self.assertTrue(study.sheet(self.items).samples>self.items[-1].end)
        extra = tuple(art.Mora(i*SR,(i+1)*SR,60,k[:-1],k[-1])
                      for i,k in enumerate(("tyu","she","che","je")))
        self.assertEqual(art.from_score(study.sheet(extra)),extra)

    def test_preview_edit_is_local_and_has_no_pitch_input(self):
        net = en.Release(en.Structure(8))
        with torch.no_grad():
            net.common.fill_(-.5)
        values = en.proposal(net,dict(level=1.,tilt=.6),self.items,self.marks)
        self.assertAlmostEqual(values[1][1][1],.6*values[1][1][0],places=5)
        n = 256
        state = {en.CONTROL:values}
        base = np.tile(self.p,(4,1))
        altered = en.apply(state,base,self.items,self.marks,8*HOP)
        np.testing.assert_array_equal(altered[:88],base[:88])
        np.testing.assert_array_equal(altered[137:],base[137:])
        self.assertLess(altered[134,0],base[134,0])
        np.testing.assert_array_equal(altered[:,ac.PITCH],base[:,ac.PITCH])
        base[:,ac.PITCH] += 1200.
        transposed = en.apply(state,base,self.items,self.marks,8*HOP)
        np.testing.assert_array_equal(transposed[:,:ac.PITCH],altered[:,:ac.PITCH])
        for i,v in ((0,1.),(1,12.01),(1,float("inf"))):
            bad = np.asarray(values)
            bad[i,0,0] = v
            with self.assertRaises(ValueError):
                en.changes(self.items,self.marks,0,n,bad.tolist())

    def test_render_simulation_matches_control_and_level_analysis(self):
        e = en.Window(0,study.PRE*HOP,.23*SR,np.zeros(en.INPUTS))
        t = (np.arange(study.T)+.5)*HOP
        knots = np.array([[0.,-5.],[-3.,-4.],[-6.,-7.]],np.float32)
        db = e.basis(t)@knots
        p = self.p.copy()
        # Evaluate the exact production transformation with an equivalent lead.
        length = 100
        items = (art.Mora(0,length*HOP,60,"","a"),)
        prior = np.concatenate((self.p[:length-study.PRE],p))
        raw = en.apply({en.CONTROL:[knots.tolist()]},prior,items,np.array([[0,0]]),0)[-study.T:]
        expected = balance.match(raw,"partial")
        x = torch.as_tensor(p)[None]
        y = self.sim.controls(x,torch.from_numpy(db)[None])
        np.testing.assert_allclose(y[0,1:].detach().numpy(),expected[1:],atol=2.e-6)
        np.testing.assert_allclose(self.sim.readout(torch.from_numpy(self.y)[None])[0,5:-5].numpy(),
                                   study.measurements(p)[5:-5],atol=.025)

    def test_frozen_render_gradients_in_both_conditions(self):
        p = self.p.copy()
        event = en.Window(0,study.PRE*HOP,.23*SR,np.ones(en.INPUTS,np.float32))
        t = (np.arange(study.T)+.5)*HOP
        x,y = study.observe(event,t,p)
        obs = study.Record("nit",0,event.features,event.basis(t),x,y,np.stack([p,p]),
                           p[:,ac.PITCH:ac.PITCH+1],np.ones(len(self.y),np.float32))
        other = study.Record(**dict(vars(obs),domain="pjs",index=1))
        panel = study.Study([obs,other],torch.device("cpu"),"train")
        for objective in ("wave","control"):
            model = en.Release(en.Structure(8))
            batch = panel.sample(np.random.default_rng(321),2)
            e,_ = self.sim.compare(model,batch,precision.generator(panel.device,312,1,4),objective)
            study.cost(e+2.).backward()
            self.assertTrue(model.common.grad.isfinite().all())
            self.assertGreater(model.common.grad.abs().sum(),0.)
            self.assertTrue(all(p.grad is None for p in self.sim.decoder.parameters()))
        panel.role = "valid"
        with self.assertRaises(ValueError):
            panel.sample(np.random.default_rng(0),2)
        p[:,ac.STRENGTH] = 0.
        self.assertIsNone(study.observe(event,t,p))
