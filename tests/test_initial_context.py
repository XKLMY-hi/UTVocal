import unittest

import numpy as np

from experiments import initial_context as ctx, initial_reference as ref, initial_probe as probe
from experiments import onset_retrieval as search
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP


class OnsetDistance(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(21).uniform(
            -.7,0,(search.COUNT,len(probe.OFFSETS),ac.CHANNELS)).astype(np.float32)

    def test_relative_to_level_and_no_pitch_channel(self):
        y = self.x.copy()
        y[:,:,ac.LEVEL] += .125
        y[:,:,ac.BANDS] += .125
        y[:,:,ac.PITCH] = 500.
        for v in search.compare(self.x,y).values():
            np.testing.assert_array_equal(v["forward"],np.arange(search.COUNT))
            np.testing.assert_array_equal(v["inverse"],np.arange(search.COUNT))
            np.testing.assert_allclose(v["db"],0,atol=2.e-5)

    def test_symmetric_limited_lag_and_ties(self):
        q = search.descriptors(self.x)["bands"]
        r = np.roll(q,4,axis=1)
        d = search.distance(q,r)
        np.testing.assert_array_equal(d,search.distance(r,q).T)
        np.testing.assert_array_equal(d.diagonal(),0)
        np.testing.assert_array_equal(search.lookup(0*d)["inverse"],-1)
        with self.assertRaises(ValueError):
            search.lookup(d[:-1])

    def test_cyclic_confusions_and_held_vowel(self):
        intended = np.arange(search.COUNT)
        d = np.ones((search.COUNT,search.COUNT))
        d[intended,np.roll(intended,1)] = 0
        result = search.lookup(d)
        np.testing.assert_array_equal(result["forward"],np.roll(intended,1))
        np.testing.assert_array_equal(result["inverse"],np.roll(intended,-1))
        data = {(k,v):(None,x) for k,x in zip(probe.ROWS,self.x,strict=True) for v in probe.VOWELS}
        held = search.held_vowel(data,"u")
        self.assertFalse(any(b=="u" for _,b in search.exclude(data,"u")))
        self.assertEqual(search.summary([held])["bands"]["inverse"]["correct"],search.COUNT)


class InitialContext(unittest.TestCase):
    def test_oto_pair_requires_same_file_and_second_position(self):
        first = dict(wav="source.wav",start_sample=0,preutterance_ms=100.)
        other = dict(first,start_sample=4410*4,preutterance_ms=200.)
        self.assertEqual(ctx.repeated(first,other,44100),500.)
        self.assertIsNone(ctx.repeated(first,dict(other,wav="independent.wav"),44100))
        with self.assertRaises(ValueError):
            ctx.repeated(first,dict(other,start_sample=44100),44100)

    def test_shortening_context_keeps_landmark(self):
        a,b = np.arange(150*HOP),np.arange(200*HOP)
        for n in (10,23):
            items = ctx.panel(a,n*HOP,b,50*HOP)
            for key,(y,mark) in items.items():
                self.assertEqual(y[mark],(n if key.startswith("first") else 50)*HOP)
            self.assertEqual(items["matched"][1],items["first"][1])
            self.assertEqual(items["first80"][1],min(n,16)*HOP)
            self.assertEqual(items["second80"][1],16*HOP)
        with self.assertRaises(ValueError):
            ctx.panel(a,10*HOP,b,5*HOP)

    def test_identical_isolated_baseline(self):
        a = np.random.default_rng(42).normal(0,.1,180*HOP).astype(np.float32)
        for n in (0,15*HOP,65*HOP):
            y = ctx.observation(a,n)
            np.testing.assert_array_equal(y[40+probe.OFFSETS],ref.waveform(a,n))
        with self.assertRaises(ValueError):
            ctx.observation(a,len(a)-1)
