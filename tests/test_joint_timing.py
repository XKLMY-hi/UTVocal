from itertools import combinations, product
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import attack_alignment as al, fit_joint_timing as ft, held_clock as held
from utvocal import articulation as art
from utvocal.articulation import Mora
from utvocal.dsp import HOP
from utvocal.joint.recordings import Note,Phone


class HeldOnsetTimes(unittest.TestCase):
    def test_common_eligibility_for_both_clocks(self):
        moras = (Mora(40*HOP,60*HOP,60,"s","a"),Mora(61*HOP,90*HOP,60,"n","u"))
        events = [SimpleNamespace(nucleus=(m.nucleus,m.start,m.end)) for m in moras]
        times = {"old":[41*HOP,63*HOP],"new":[HOP,65*HOP]}
        y,positions,skipped = held.onset_ids(moras,events,times,110)
        self.assertEqual(skipped,1)
        self.assertEqual(len(y),1)
        np.testing.assert_array_equal(positions["new"]-positions["old"],2)
        np.testing.assert_array_equal(positions["truth"],positions["written"])
        with self.assertRaises(ValueError):
            held.onset_ids(moras,events[:1],times,110)

    def test_vowel_only_songs(self):
        m = Mora(0,50*HOP,64,"","a")
        y,pos,skipped = held.onset_ids([m],[None],{"old":[HOP]},65)
        self.assertEqual(skipped,0)
        self.assertFalse(held.onsets(None,None,{},y,pos))


def brute(left,right):
    for n in range(min(len(left),len(right)),-1,-1):
        matches = []
        for x in combinations(range(len(left)),n):
            for y in combinations(range(len(right)),n):
                if all(left[i]==right[j] for i,j in zip(x,y)):
                    matches.append(set(zip(x,y)))
        if matches:
            return tuple(sorted(set.intersection(*matches))),n


def example(singer="nit",key="song",symbols=None):
    symbols = art.INITIALS if symbols is None else symbols
    items = tuple(art.Mora(24000*i+12000,24000*i+36000,65,k,"a") for i,k in enumerate(symbols))
    times = [(m.start-(3500 if m.initial else 0),m.start) for m in items]
    return al.Matched(singer,key,"train",items,np.arange(len(items)),np.array(times),
                      np.zeros(len(items),bool),key)


class AttackAlignment(unittest.TestCase):
    def test_forced_matches_with_repeated_lyrics(self):
        seq = [tuple(t) for n in range(5) for t in product("ai",repeat=n)]
        for left in seq:
            for right in seq:
                self.assertEqual(al.forced(left,right),brute(left,right))
        self.assertEqual(al.forced("kaka","ka"),((),2))

    def test_neither_unmatched_phones_nor_recorded_time_select_matches(self):
        words = (art.Mora(0,1000,62,"k","a"),art.Mora(1000,2000,64,"","i"))
        def make(length):
            return SimpleNamespace(singer="pjs",key="key",split="train",source="digest",
                notes=(Note(0,1000,62),Note(1000,2000,64)),
                phones=(Phone("SP",0,100),Phone("cl",100,160),Phone("k",160,length),
                        Phone("a",length,900),Phone("o",900,1350),Phone("i",1350,1900)))
        q,summary = al.link(make(200),words)
        r,_ = al.link(make(700),words)
        self.assertEqual(summary["observed"],3)
        self.assertEqual(summary["forced"],2)
        np.testing.assert_array_equal(q.closure,[True,False])
        np.testing.assert_array_equal(q.select,r.select)
        np.testing.assert_array_equal(q.observed,[[160,200],[1350,1350]])
        self.assertFalse(np.array_equal(q.observed,r.observed))

    def test_notes_must_match(self):
        row = SimpleNamespace(notes=(Note(0,200,61),))
        with self.assertRaises(ValueError):
            al.link(row,(art.Mora(0,200,60,"","e"),))

    def test_duplicate_and_external_training_denied(self):
        one = example()
        two = example("pjs")
        self.assertIsInstance(ft.summary([one,two]),list)
        with self.assertRaises(ValueError):
            ft.summary([one,two,one])
        with self.assertRaises(ValueError):
            ft.summary([one,two,example("research")])
        with self.assertRaises(ValueError):
            ft.summary([one])


class JointTiming(unittest.TestCase):
    def setUp(self):
        self.flat = art.Timing(np.zeros((art.CHANNELS,2)),np.zeros((len(art.INITIALS),2)))

    def test_closure_is_not_an_ordinary_p(self):
        one,two = example(),example("pjs")
        q = art.INITIALS.index("p")
        one.closure[q] = True
        one.observed[q,0] -= 8000
        baseline,counts = ft.centers([one,two])
        self.assertEqual(counts["nit"]["p"]["ordinary"],0)
        self.assertEqual(counts["nit"]["p"]["closure"],1)
        self.assertAlmostEqual(baseline[q,1]-baseline[q,0],3500/48)
        self.assertEqual(baseline[0,0],baseline[0,1])

    def test_held_singer_with_zero_cvs_is_kept(self):
        vowels = example(symbols=("",)*4)
        alone = ft.evaluate([vowels],self.flat)["all"]
        self.assertEqual(alone["notes"],4)
        self.assertEqual(alone["with_width"],0)
        self.assertIsNone(alone["width"])
        self.assertIsNone(alone["criterion"])
        other = example("pjs",symbols=("p",))
        both = ft.evaluate([vowels,other],self.flat)["all"]
        self.assertEqual(both["with_width"],1)
        self.assertEqual(both["singers"],2)
        self.assertAlmostEqual(both["width"],3500/48-5)
        self.assertAlmostEqual(both["p_mae"],both["width"])

    def test_preserve_vowel_locations_when_combining(self):
        center = self.flat.medians.copy()
        center[:,1] = 25.
        anchor = art.Timing(self.flat.weights,center)
        x = ft.combine(self.flat,anchor)
        np.testing.assert_array_equal(x.medians,25.)
        items = example().items
        np.testing.assert_array_equal(x.predict(items)[:,1],anchor.predict(items)[:,1])

    def test_ordinary_fit_and_invalid_weight_checks(self):
        variants,stats = ft.variants([example(),example("pjs")],self.flat)
        self.assertEqual(len(variants),13)
        self.assertEqual(stats["pjs"]["p"]["ordinary"],1)
        for model in variants.values():
            q = model.predict(example().items)
            self.assertTrue((q[:,0]<=q[:,1]).all())
        with self.assertRaises(ValueError):
            ft.robust(np.ones((2,1)),np.zeros(2),np.zeros(2),1.,2.)
