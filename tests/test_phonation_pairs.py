import unittest

from experiments import phonation_pairs as pp


class Phonation(unittest.TestCase):
    @staticmethod
    def measure(cents,balance):
        x = {k:0. for k in pp.vq.BASIC+pp.vq.PITCHED}
        x["h1h2_db"] = balance
        return pp.vq.Measurement(x,cents,None)

    def test_note_system_modes_and_takes(self):
        self.assertEqual(pp.parse("cut/b4_OE_pressedta_2.wav"),((70,"OE","pressedta"),2))
        self.assertEqual(pp.parse("cut/H3_A_flow.wav"),((59,"A","flow"),1))
        self.assertEqual(pp.parse("cut/g4#_I_breathy.wav"),((68,"I","breathy"),1))
        self.assertIsNone(pp.parse("cut_norm/G4_I_pressed_norm.wav"))
        self.assertIsNone(pp.parse("__MACOSX/cut/G4_I_pressed.wav"))
        for invalid in ("c6_U_breathy","C4_U_unknown","G4_I_neutral_4","A3_XX_flow","../C4_I_breathy"):
            with self.assertRaises(ValueError):
                pp.parse("cut/"+invalid+".wav")

    def test_stability_uses_pitch_match_and_nominal_note(self):
        a,b,c = [self.measure(x,1.) for x in (0.,50.,51.)]
        self.assertTrue(pp.stable(a,b,69))
        self.assertFalse(pp.stable(a,c,69))
        self.assertFalse(pp.stable(a,b,57))
        self.assertFalse(pp.stable(a,b,69,tolerance=25))
        self.assertFalse(pp.stable(self.measure(None,1.),b,69))

    def test_pairing_does_not_pool_nearby_notes_or_other_vowels(self):
        m = self.measure
        cases = {(69,"E","neutral"):m(0.,5.),(69,"E","pressed"):m(50.,-1.),
                 (68,"A","pressed"):m(-110.,4.),(69,"A","neutral"):m(2.,9.),
                 (68,"U","neutral"):m(-100.,10.),(68,"U","pressed"):m(-25.,15.),
                 (68,"I","neutral"):m(1200.,1.),(68,"I","pressed"):m(1200.,2.),
                 (68,"Y","neutral"):m(None,1.),(68,"Y","pressed"):m(-100.,0.)}
        r = pp.subset(cases,"pressed")
        self.assertEqual([r[k]["n"] for k in ("paired","stable","near","selected")],[4,3,2,1])
        self.assertEqual(r["pressure"]["median"],-6.)
        self.assertEqual(r["pressure"]["fixed_mae"],1.)
        self.assertEqual(r["pressure"]["better"],1)
        self.assertEqual(r["by_note"]["69-74"]["n"],1)
        self.assertEqual(pp.subset(cases,"pressed",limit=20.)["pressure"],dict(n=0))
