import unittest

import numpy as np

from experiments import trajectory_score as ts, held_variation as hv
from utvocal import analysis_v2 as ac


class TrajectoryScore(unittest.TestCase):
    def test_energy_distances_and_permutation(self):
        y = np.array([[1.,0.],[0.,1.]])
        x = np.array([y,2*y,3*y])
        np.testing.assert_allclose(ts.energy(x,y),np.repeat(1./np.sqrt(2)/3,2))
        np.testing.assert_allclose(ts.energy(x[::-1],y),ts.energy(x,y))
        np.testing.assert_allclose(ts.energy(np.stack([y,y]),y),0.)
        np.testing.assert_allclose(ts.energy(np.stack([2*y,2*y]),y),1./np.sqrt(2))
        with self.assertRaises(ValueError):
            ts.energy(x[:1],y)
        with self.assertRaises(ValueError):
            ts.energy(x,y[0])

    def test_multivariate_score_distinguishes_structure(self):
        coherent = np.array([[-1.,-1.],[1.,1.],[1.,1.],[-1.,-1.]])
        other = coherent.copy()
        other[:,1]*=-1.
        target = coherent[0]
        np.testing.assert_allclose(ts.vs.fair_score(coherent,target),ts.vs.fair_score(other,target))
        self.assertLess(ts.energy(coherent,target),ts.energy(other,target))

    def test_measure_independent_windows_and_drop_gain(self):
        rng = np.random.default_rng(54)
        actual = rng.normal(size=(22,ac.CHANNELS))
        draws = np.stack([actual]*4)
        draws[:,:,ac.ENV]+=rng.normal(size=(4,22,1))
        draws[:,12:,ac.ENV]+=4.
        windows = [(0,1,12),(1,12,22)]
        data = ts.cells(draws,actual,windows)
        for row in data:
            for key in ("velocity","db","frame","step_error","spread","vector_error","trajectory","spectrum"):
                self.assertAlmostEqual(row[key],0.)
            self.assertAlmostEqual(row["alignment"],1.)
        draws[:,:,ac.PITCH]+=1200.
        draws[:,12:,ac.ENV.start]+=np.arange(10)
        altered = ts.cells(draws,actual,windows)
        self.assertEqual(data[0],altered[0])
        self.assertGreater(altered[1]["trajectory"],0.)
        draws[3,5,ac.ENV.start] = np.nan
        with self.assertRaises(ValueError):
            ts.cells(draws,actual,windows)

    def test_pair_draws_and_equal_singer_weights(self):
        def row(singer,value):
            data = dict(labels=dict(total=1,correct=1,matrix=[[1,0]]),
                        pitch=dict(correct=1),peak=.6)
            return dict(singer=singer,results={k:dict(draws=[data]*len(hv.SEEDS),scores=dict(db=x))
                                                for k,x in (("base",2.),("new",value))})
        cases = [row("A",0.),row("A",2.),row("B",5.)]
        d = hv.summarize(cases,["base","new"])["new"]
        self.assertEqual(d["scores"]["db"]["mean"],3.)
        self.assertEqual(d["scores"]["db"]["people"],2)
        self.assertEqual(d["scores"]["db"]["delta"]["base"]["mean"],1.)
        self.assertEqual(d["scores"]["db"]["delta"]["base"]["lower"],1)
        self.assertEqual(d["draws"][0]["labels"]["total"],3)

    def test_incomplete_historical_waveform_rejected(self):
        frozen = dict(labels={"total":12},pitch={"correct":5},scores=dict(window_db=6.))
        hv.verify_baseline(frozen,frozen["pitch"],frozen["labels"],6.)
        for field,value in [("pitch",{"correct":4}),("labels",{"total":11}),("db",6.1)]:
            args = dict(pitch=frozen["pitch"],labels=frozen["labels"],db=6.)
            args[field]=value
            with self.assertRaises(ValueError):
                hv.verify_baseline(frozen,**args)
