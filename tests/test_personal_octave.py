import unittest
from types import SimpleNamespace

from experiments import personal_octave as study
from utvocal.joint.tract import VOWELS


class OctaveTests(unittest.TestCase):
    def test_directions_and_non_paired_registers(self):
        self.assertEqual(study.pairs((45,49,52,54,57,64,66)),
                         [(0,4),(2,5),(3,6),(4,0),(5,2),(6,3)])
        with self.assertRaises(ValueError):
            study.pairs((60,72,60))

    def test_never_calibrate_on_destination_or_same_vowel(self):
        captures = []

        def choose(references, proof):
            captures.append({r.source for r in references})
            private = SimpleNamespace(coverage=[int(v != "i") for v in VOWELS],
                                      bank=lambda voice: "isolated")
            return private, dict(scaled=True)

        refs = {(s,n,v):SimpleNamespace(source=(s,n,v),vowel=v)
                for s in (0,1) for n in (2,3) for v in VOWELS}
        engine = SimpleNamespace(bank=None, proof={"field":"v0"})
        fit = SimpleNamespace(choose=choose)
        new, scaled = study.voice_for(engine, fit, refs, 1, 3, 2, "i")
        self.assertTrue(scaled)
        self.assertIsNone(engine.bank)
        self.assertEqual(new.bank, "isolated")
        self.assertEqual(captures, [{(1,3,k) for k in VOWELS if k != "i"}])
        with self.assertRaises(ValueError):
            study.voice_for(engine, fit, refs, 1, 3, 3, "i")
        refs[1,3,"u"].source = refs[0,2,"e"].source
        with self.assertRaises(ValueError):
            study.voice_for(engine, fit, refs, 1, 3, 2, "i")
        self.assertEqual(len(captures),1)
