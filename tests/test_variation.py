from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import fit_variation as fit, variation_score as score
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.joint import variation as var, sequence as seq
from utvocal.joint.recordings import Phone


def model():
    rng = np.random.default_rng(799)
    data = {s:{k:rng.normal(0.,.05,(7,var.N,var.tr.N)) for k in "aiueo"} for s in ("a","b")}
    return var.Model.fit(data,{})


def controls():
    boundaries = [0,8,16,67,73,90,139]
    notes = [60,60,61,61,63,65]
    phones = tuple(Phone(k,i*HOP,j*HOP) for k,i,j in zip(("_","k","a","a","s","i"),
                                                        boundaries[:-1],boundaries[1:],strict=True))
    script = seq.encode(phones,notes,boundaries[-1])
    x = np.zeros((139,ac.CHANNELS),np.float32)
    x[:,ac.ENV]=np.linspace(-.5,0.,var.tr.N)
    x[:,ac.PITCH]=(script.midi-69)*100.
    x[:,ac.STRENGTH] = x[:,ac.ACTIVE] = script.on
    return x,script


class Variation(unittest.TestCase):
    def test_dct_and_taper_preserve_power(self):
        np.testing.assert_allclose(var.DCT@var.DCT.T,np.eye(var.RATES),atol=1.e-12)
        np.testing.assert_allclose(var.DCT.sum(1),0.,atol=1.e-12)
        np.testing.assert_allclose(var.TAPER[:var.N]**2+var.TAPER[var.N:]**2,1.)
        a = np.random.default_rng(276).normal(size=(24,16,32))
        b = a+np.arange(16)[None,:,None]+np.arange(32)
        np.testing.assert_allclose(var.moments(a),var.moments(b),atol=1.e-10)
        cov = var.moments(a)
        factor = var.factor(cov)
        np.testing.assert_allclose(factor@factor,cov,atol=1.e-10)

    def test_equal_power_white_reference_and_serialization(self):
        process = model()
        iso = process.baseline("white")
        np.testing.assert_allclose((iso.roots**2).sum((1,2,3)),(process.roots**2).sum((1,2,3)),rtol=1.e-6)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"shared.npz"
            process.save(path)
            loaded = var.Model.load(path)
            np.testing.assert_array_equal(loaded.roots,process.roots)
            self.assertFalse(loaded.roots.flags.writeable)
            with self.assertRaises(FileExistsError):
                process.save(path)

    def test_repeatable_local_motion_independent_of_manual_pitch(self):
        process = model()
        x,script = controls()
        y = process.apply(x,script,1.5,seed=31)
        np.testing.assert_array_equal(y,process.apply(x,script,1.5,seed=31))
        np.testing.assert_array_equal(x,process.apply(x,script,0.))
        np.testing.assert_array_equal(y[~script.vowels],x[~script.vowels])
        np.testing.assert_array_equal(y[67:73],x[67:73])
        np.testing.assert_array_equal(y[:,:ac.ENV.start],x[:,:ac.ENV.start])
        np.testing.assert_array_equal(y[:,ac.ENV.stop:],x[:,ac.ENV.stop:])
        self.assertGreater(abs(y-x).max(),.01)
        self.assertGreater(abs(y-process.apply(x,script,1.5,seed=32)).max(),.01)
        x[:,ac.PITCH]+=1200.
        high = process.apply(x,script,1.5,seed=31)
        np.testing.assert_array_equal(y[:,ac.ENV],high[:,ac.ENV])
        for i,j in [(16,67),(90,139)]:
            np.testing.assert_allclose(var.tr.zero_gain(y[i:j,ac.ENV].mean(0)),
                                       var.tr.zero_gain(x[i:j,ac.ENV].mean(0)),atol=4.e-7)
        self.assertLessEqual(abs(y[:,ac.ENV]-x[:,ac.ENV]).max()*var.tr.DB,24.0001)

    def test_deactivated_voicing_and_malformed_input(self):
        process = model()
        x,script = controls()
        x[:,ac.STRENGTH]=.65
        np.testing.assert_array_equal(x,process.apply(x,script,1.5))
        with self.assertRaises(ValueError):
            process.apply(x[:-1],script,1.5)
        with self.assertRaises(ValueError):
            process.apply(x,script,1.5,seed=-1)
        with self.assertRaises(ValueError):
            var.Model.fit({"a":{"a":np.zeros((16,32))}},{})

    def test_proper_score_normalization_and_ensemble_permutation(self):
        target = np.array([2.,1.])
        y = np.array([[1.,3.],[3.,3.]])
        np.testing.assert_allclose(score.fair_score(y,target),[0.,2.])
        z = np.array([[1.,3.],[1.,3.],[1.,3.]])
        np.testing.assert_allclose(score.fair_score(z,target),[1.,2.])
        np.testing.assert_allclose(score.fair_score(y[::-1],target),score.fair_score(y,target))
        with self.assertRaises(ValueError):
            score.fair_score(y[:1],target)

    def test_holdout_and_other_sources_refused(self):
        from types import SimpleNamespace
        for s,part in (("nit","test"),("pjs","valid"),("all","train")):
            with self.assertRaisesRegex(ValueError,"training"):
                fit.sample([SimpleNamespace(split=part,singer=s)])
