import unittest

import numpy as np

from experiments import short_variation as trial
from tests.test_variation import model


class ShortVariation(unittest.TestCase):
    def test_temporal_redistribution_preserves_power_and_pitch_blindness(self):
        m = model()
        def covariance(x):
            return (x.roots.astype(float)@x.roots.astype(float).swapaxes(-2,-1))
        power = np.trace(covariance(m),axis1=-2,axis2=-1)
        for name in trial.sv.METHODS:
            y = trial.sv.modes(m,name)
            p = np.trace(covariance(y),axis1=-2,axis2=-1)
            np.testing.assert_allclose(p.sum(1),power.sum(1),rtol=1.e-6)
            if name=="flat":
                np.testing.assert_allclose(covariance(y).sum(1),covariance(m).sum(1),atol=1.e-7)
            else:
                self.assertTrue((p[:,0]<power[:,0]).all())
            self.assertEqual(m.proof,y.proof)
        with self.assertRaises(ValueError):
            trial.sv.modes(m,"unknown")

    def test_system_rejects_untested_gains(self):
        m = model()
        self.assertIs(trial.system(m,"base")[0],m)
        self.assertIs(trial.system(m,"trained/2.0")[0],m)
        with self.assertRaises(ValueError):
            trial.system(m,"band/3.0")

    def test_choice_uses_equal_songs_and_includes_no_motion(self):
        def group(scores):
            def row(cost):
                return {k:cost if k=="velocity" else 0. for k in trial.WEIGHTS}
            return dict(songs={str(i):row(c) for i,c in enumerate(scores)},mean=row(0.))
        data = {"nit":{"base":group([.8]),"flat/1.0":group([1.1])},
                "pjs":{"base":group([.9,.9,.9,.9]),"flat/1.0":group([.7,.7,.7,.7])}}
        self.assertEqual(trial.select(data)["best"],"base")

class HeldReplay(unittest.TestCase):
    def test_controls_are_disjoint_and_baseline_checks_four_draws(self):
        from copy import deepcopy
        from experiments import held_short as hs
        r = dict(scores={k:1. for k in trial.WEIGHTS},draws=[dict(pitch=1,labels=2)]*4)
        old = dict(singer="a",key="song",windows=3,results=dict(base=deepcopy(r)))
        new = dict(singer="a",key="song",windows=3,results=dict(base=deepcopy(r),test=deepcopy(r)))
        merged = hs.combine(old,new,["base"],["test"],True)
        self.assertEqual(set(merged["results"]),{"base","test"})
        self.assertAlmostEqual(merged["results"]["test"]["scores"]["cost"],1.95)
        with self.assertRaises(ValueError):
            hs.combine(old,new,["base"],["test","base"],True)
        with self.assertRaises(ValueError):
            hs.combine(old,dict(new,key="other"),["base"],["test"],True)
        new["results"]["base"]["draws"][-1] = dict(pitch=2,labels=2)
        with self.assertRaises(ValueError):
            hs.combine(old,new,["base"],["test"],True)
