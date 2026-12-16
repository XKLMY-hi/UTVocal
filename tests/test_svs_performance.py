"""Musical phrasing is predicted from written events, separately from note pitch."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from experiments import fit_performer as fit
from utvocal import acoustic as am,articulation as art,analysis_v2 as ac,tuning
from utvocal.dsp import SR,HOP
from utvocal.svs import cadence,musicianship as mu


class PerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.items = (art.Mora(0,SR//2,63,"k","a"),art.Mora(SR//2,2*SR,67,"","e"),
                     art.Mora(3*SR,4*SR,62,"m","i"))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_relative_score_only_and_silence(self):
        def build(items):
            return mu.clock(am.units(items),SR*4+11,137)
        a = build(self.items)
        b = build([replace(m,midi=m.midi+7) for m in self.items])
        np.testing.assert_array_equal(a.features,b.features)
        self.assertEqual(a.features.shape,(801,tuning.CHANNELS+mu.EXTRA))
        self.assertFalse(a.features[~a.active].any())
        y = np.tile([.1,0.,.76,-.25],(len(a.base),1))
        v = mu.sustain(a,y)
        for i in range(len(self.items)):
            self.assertAlmostEqual(v[(a.index==i)&a.active].mean(),0.,places=5)
        self.assertGreater(np.std(v),20.)
        self.assertFalse(v[~a.active].any())
        p = mu.motion(a,y,1.)
        np.testing.assert_array_equal(p[~a.active],a.base[~a.active])
        np.testing.assert_allclose(mu.motion(b,y,1.),p+700.,atol=.001)
        with self.assertRaises(ValueError):
            mu.motion(a,y,np.nan)

    def test_oscillation_separates_slow_bend_and_periodic_depth(self):
        t = (np.arange(192)+.5)*HOP/SR
        slow = 80.-120.*t+20*t*t
        self.assertEqual(float(fit.oscillation(t,slow)[0]),0.)
        for phase in (0.,.5,2.5):
            keep = np.arange(len(t))%7!=0
            voice = slow+65*np.sin(2*np.pi*5.75*t+phase)
            x = fit.oscillation(t[keep],voice[keep])
            self.assertAlmostEqual(x[0],.65,places=3)
            self.assertAlmostEqual(x[1]+5.6,5.75,places=3)

    def test_note_phase_is_independent_of_an_earlier_phrase(self):
        def predict(items):
            c = mu.clock(am.units(items),SR*4,0)
            y = np.tile([.1,0.,.76,-.25],(len(c.base),1))
            v = cadence.sustain(c,y)
            for i in range(len(items)):
                self.assertAlmostEqual(v[(c.index==i)&c.active].mean(),0.,places=5)
            self.assertFalse(v[~c.active].any())
            self.assertGreater(np.std(v),10.)
            return v
        a = predict(self.items)
        b = predict([replace(self.items[-1],midi=73)])
        np.testing.assert_array_equal(a[600:],b[600:])

    def test_pickups_fill_only_the_pre_beat_gap(self):
        q = np.arange(810,dtype=np.float32)
        marks = np.asarray([[-10*HOP,0],[SR//2,SR//2],[3*SR-15*HOP,3*SR]])
        z = cadence.pickups(q,self.items,marks,10*HOP)
        np.testing.assert_array_equal(z[:10],10.)
        np.testing.assert_array_equal(z[595:610],610.)
        np.testing.assert_array_equal(z[10:595],q[10:595])
        np.testing.assert_array_equal(z[610:],q[610:])
        np.testing.assert_array_equal(q,np.arange(len(q)))

    def test_phrase_edge_shrinkage_never_targets_connected_notes_or_rests(self):
        c = mu.clock(am.units(self.items),4*SR,0)
        mask = fit.edge_prior(c)
        self.assertTrue((mask[:5]==1.).all())
        self.assertTrue((mask[95:105]==0.).all())
        self.assertTrue((mask[395:400]==1.).all())
        self.assertFalse(mask[~c.active].any())
        with self.assertRaises(ValueError):
            list(fit.utterances(None,"valid",.4))

    def test_gain_invariance_and_missing_supervision(self):
        c = mu.clock(am.units(self.items),4*SR,0)
        p = np.zeros((len(c.base),ac.CHANNELS))
        p[:,ac.LEVEL] = -.45+.05*np.sin(c.age*6)
        p[:,ac.STRENGTH] = c.active
        p[:,ac.PITCH] = c.base
        y,w = fit.labels(c,p)
        p[:,ac.LEVEL] -= .1
        q,r = fit.labels(c,p)
        np.testing.assert_allclose(y,q,atol=1.e-6)
        np.testing.assert_allclose(w,r)
        p[:,ac.PITCH] += 1200.
        _,r = fit.labels(c,p)
        self.assertFalse(r[:,(0,2,3)].any())
        self.assertTrue(r[:,1].any())
        row = fit.Utterance("valid","fixture","song",c.features,y,w)
        with self.assertRaises(ValueError):
            fit.Crops([row],320,"cpu")
        draws = fit.Crops([replace(row,role="train")],320,"cpu")
        for context in (False,True):
            net = mu.PerformanceModel(mu.Structure(width=32,depth=2,context=context))
            x,y,w = draws.batch(np.random.default_rng(7),2)
            loss = fit.errors(net(x),y,w)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            model = mu.Performer(net,"cpu")
            p = model.predict(am.units(self.items),4*SR,0)
            self.assertEqual(p.shape,(800,))
            self.assertLessEqual(float(abs(p-c.base).max()),240.01)
