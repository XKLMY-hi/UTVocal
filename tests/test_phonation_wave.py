import unittest

import numpy as np
import torch

from experiments import phonation_wave as pw


def entry(note,i):
    vals = {k:float(i) for k in pw.METRICS}
    return pw.vq.Measurement(vals,(note-69)*100.,np.array([float(i),-float(i)]))


class PhonationWave(unittest.TestCase):
    def test_gallery_requires_all_neighboring_classes_and_excludes_its_note(self):
        keys = [(69,"A","neutral")]
        data = {(n,k,"neutral"):entry(n,i) for n in (67,68,69,70,71)
                for i,k in enumerate(pw.pairs.VOWELS)}
        data[keys[0]] = entry(69,40)
        data[68,"A","pressed"] = entry(68,200)
        table = pw.vowels(keys,data)
        np.testing.assert_array_equal(table[0][1][:,0],np.arange(9))
        self.assertEqual(pw.label(entry(69,0),table[0]),1)
        self.assertEqual(pw.label(entry(69,.5),table[0]),0)
        self.assertNotIn(0,pw.vowels(keys,{k:v for k,v in data.items() if k[1]!="I"}))

    def test_all_output_conditions_use_identical_targets_and_failures_count(self):
        keys = [(69,k,"neutral") for k in "AIU"]
        data = {(69,k,v):entry(69,i+(v=="pressed")) for v in ("neutral","pressed")
                for i,k in enumerate("AIU")}
        unstable = pw.vq.Measurement({},None,None)
        outputs = dict(base=[entry(69,i) for i in range(3)],pressure=[entry(69,1),unstable,entry(69,3)])
        gallery = {i:(i,np.stack([entry(69,j).envelope for j in range(3)])) for i in range(3)}
        r = pw.compare(keys,"neutral","pressed",data,outputs,gallery)
        self.assertEqual((r["n"],r["common"],r["gallery"]),(3,2,3))
        self.assertEqual(r["systems"]["pressure"]["metrics"]["spectrum"]["closer"],2)
        self.assertEqual(r["systems"]["base"]["vowel"],3)
        self.assertEqual(r["systems"]["pressure"]["vowel"],1)

    def test_sustained_gesture_has_no_attack_or_unasked_dimensions(self):
        p = torch.zeros(2,64,46)
        self.assertIsNone(pw.gesture(p,pw.ARMS["base"]))
        g = pw.gesture(p,pw.ARMS["pressure"])
        self.assertFalse(g.attack.any())
        self.assertTrue((g.col(pw.ex.PRESSURE)==1).all())
        self.assertEqual(sum(g.enabled),1)
        self.assertEqual(g.curves.shape,(2,64,5))
