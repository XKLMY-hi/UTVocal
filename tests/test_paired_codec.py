from copy import deepcopy
from unittest import TestCase

from experiments.paired_codec import MEASURES,SHIFTS,compare,match


def panel():
    rows = []
    for i in range(4):
        r = dict(family="vocalset/"+str(i%2),style="",mode="auto",source=str(i),
                 input_sha256="a"+str(i),reference_sha256="b"+str(i),
                 offset=300,samples=57600,native_rate=44100,gain_error=0.,
                 systems={"full":dict.fromkeys(MEASURES,.4)},
                 edits={k:dict(eligible=10,hits=7,octave=1,missed=1,extra=2,originally_undetected=5)
                        for k in SHIFTS})
        rows.append(r)
    return rows


class WavePairs(TestCase):
    def test_ratios_keep_same_sources(self):
        left,right = panel(),panel()
        for i,r in enumerate(right):
            r["edits"]["100"]["hits"] += i%2
            r["systems"]["full"]["spectral_convergence"] -= .1*(i%2)
        report = compare(left,right,repeats=50)
        sc = report["vocalset"]["metrics"]["spectral_convergence"]
        self.assertAlmostEqual(sc["paired_mean"],-.05)
        self.assertEqual(sc["lower"],2)
        self.assertEqual(report["vocalset"]["edits"]["100"]["bootstrap_95"],[.05,.05])
        self.assertEqual(report["vocalset/0"]["edits"]["100"]["delta"],0.)

    def test_all_missing_and_no_applicable_edits(self):
        a = panel()
        for r in a:
            for e in r["edits"].values():
                e.update(eligible=0,hits=0,missed=0,octave=0)
        self.assertIsNone(compare(a,a,repeats=5)["vocalset"]["edits"]["0"]["delta"])
        for r in a:
            r.update(family="generated/shaker",edits={},mode="material")
        self.assertFalse(compare(a,a,repeats=5)["generated"]["edits"])

    def test_tampered_clock_and_reference(self):
        a = panel()
        for k in ("samples","offset","input_sha256","reference_sha256","source","style"):
            b = deepcopy(a)
            b[0][k] = None
            with self.assertRaises(ValueError):
                match(a,b)
        for key in ("eligible","originally_undetected","hits","extra"):
            b = deepcopy(a)
            b[0]["edits"]["0"][key] += 70
            with self.assertRaises(ValueError):
                match(a,b)
        with self.assertRaises(ValueError):
            match(a+a,a+a)
