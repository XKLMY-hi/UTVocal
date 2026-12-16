from dataclasses import replace
import unittest

import numpy as np

from experiments import nucleus_octave, nucleus_support as ns
from tests.test_tract import field, references
from utvocal.joint import scaling


def layer():
    refs = tuple(references())
    vals = {(k,r.vowel):replace(r,source=k+"_"+r.vowel,
                               envelope=r.envelope+np.linspace(-.12,.12,32))
            for k in ns.jb.ROLES for r in refs}
    return ns.jb.bt.Layer("example",65,refs,vals,[])


class NucleusSupport(unittest.TestCase):
    def test_folds_hide_entire_rows(self):
        x = layer()
        roles = []
        for k in ns.PANELS:
            direct,cv,excluded = ns.partitions(x,k,"u")
            sources = {r.source for r in cv}
            self.assertEqual(len(direct),4)
            self.assertEqual(len(cv),4*(11-len(excluded)))
            self.assertFalse(any(r.vowel=="u" for r in direct+cv))
            self.assertFalse({r.source for (role,_),r in x.targets.items() if role in excluded}&sources)
            roles.extend(excluded)
        self.assertCountEqual(roles,ns.jb.ROLES)
        self.assertEqual(len(ns.partitions(x,None)[1]),55)

    def test_cloned_or_mislabeled_waves_are_not_evidence(self):
        x = layer()
        x.targets["n","i"] = x.targets["g","i"]
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            ns.partitions(x,"gzbp")
        x = layer()
        x.targets["n","i"] = x.targets["n","u"]
        with self.assertRaisesRegex(ValueError,"mislabeled"):
            ns.partitions(x,"thr","u")
        with self.assertRaises(ValueError):
            ns.partitions(x,"unknown")

    def test_separate_arms_and_fixed_pitch_coverage(self):
        x = layer()
        f = field()
        est = scaling.Estimator(f,scaling.Atlas.from_field(f,"a"*64))
        a,b,_ = ns.partitions(x,"ksnm","o")
        results = ns.choices(est,"a"*64,a,b)
        self.assertEqual(tuple(results),ns.METHODS)
        self.assertFalse(any(z.coverage[4] for z in results.values()))
        np.testing.assert_allclose(results["balanced"].code,
                                   .5*(results["single"].code+results["syllables"].code))
        x.targets["k","i"].envelope[:]=10.
        x.targets["g","o"].envelope[:]=20.
        c,d,_ = ns.partitions(x,"ksnm","o")
        again = ns.choices(est,"a"*64,c,d)
        for k in again:
            np.testing.assert_array_equal(again[k].code,results[k].code)

    def test_repeated_targets_raise(self):
        row = dict(vowel="i",role="h",layer="CV",fold="thr",available=True,scores={})
        with self.assertRaisesRegex(ValueError,"Repeated"):
            ns.summary([row,row])

    def test_other_gallery_includes_only_unused_rows(self):
        x = layer()
        roles = ("t","h","r")
        ix,same,rest = nucleus_octave.galleries(x,roles)
        self.assertEqual([tuple(ns.jb.ROLES)[i] for i in ix],list(roles))
        np.testing.assert_allclose(rest[0],same[1:].mean(0))
        x.targets["t","i"].envelope[3] += 4.
        x.targets["g","i"].envelope[5] -= 9.
        _,changed,again = nucleus_octave.galleries(x,roles)
        np.testing.assert_allclose(rest[0],again[0])
        np.testing.assert_allclose(changed[1:],same[1:])
        self.assertGreater(abs(again[1]-rest[1]).max(),1.)
        with self.assertRaises(ValueError):
            nucleus_octave.galleries(x,("s",))
