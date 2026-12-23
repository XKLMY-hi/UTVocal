import json
import unittest

from utvocal.gen2 import bank
from utvocal.gen2.register_coverage import Coverage, Position


def take(
    key, pitch, *, file=None, layer=None, voice="main", syllable="ka", effort=None
):
    return bank.Take(
        key, file or key, voice, syllable, pitch, (0.0,) * 48, layer, effort=effort
    )


class RegisterCoverageTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            take("lower", 56.0, layer="one"),
            take("upper", 68.0, layer="two", effort=1.0),
            take("other", 61.0, layer="one", syllable="hi"),
            take("alternate", 74.0, voice="contrast"),
        ]
        self.bank = bank.Bank(self.rows)
        self.table = Coverage.collect(self.bank, "main")

    def test_direction_outside_and_internal_gaps(self):
        self.assertEqual(self.table.locate("a", 50), Position(56.0, -6.0, -6.0))
        self.assertEqual(self.table.locate("a", 73.5), Position(68.0, 5.5, 5.5))
        self.assertEqual(self.table.locate("a", 62), Position(56.0, 6.0, 0.0))
        self.assertEqual(self.table.locate("a", 63), Position(68.0, -5.0, 0.0))
        self.assertEqual(self.table.locate("a", 68), Position(68.0, 0.0, 0.0))

    def test_unobserved_vowel_and_voice_are_separate(self):
        self.assertEqual(self.table.locate("e", 61), Position(None, None, None))
        self.assertEqual(self.table.locate("i", 70), Position(61.0, 9.0, 9.0))
        self.assertEqual(
            Coverage.collect(self.bank, "contrast").locate("a", 70),
            Position(74.0, -4.0, -4.0),
        )

    def test_pin_and_layer_are_strict(self):
        layer = Coverage.collect(self.bank, "main", layer="one")
        self.assertEqual(layer.locate("a", 68).outside, 12.0)
        pin = Coverage.collect(self.bank, "main", uid="lower")
        self.assertEqual(pin.locate("i", 61).nearest, None)
        for kwargs in (
            {"layer": "absent"},
            {"uid": "alternate"},
            {"uid": "lower", "layer": "two"},
        ):
            with self.assertRaises(ValueError):
                Coverage.collect(self.bank, "main", **kwargs)

    def test_each_recording_votes_once_in_a_named_layer(self):
        repeated = [
            take("r" + str(j), 59.0, file="single", layer="t") for j in range(20)
        ]
        rows = [*repeated, take("a", 60.0, layer="t"), take("b", 61.0, layer="t")]
        for order in (rows, rows[::-1]):
            self.assertEqual(
                Coverage.collect(bank.Bank(order), "main").locate("a", 70).nearest, 60.0
            )

    def test_unlabelled_layers_do_not_collapse(self):
        b = bank.Bank([take("a", 50.0, file="s"), take("b", 70.0, file="s")])
        c = Coverage.collect(b, "main")
        self.assertEqual(c.centers[0], (50.0, 70.0))
        self.assertEqual(c.locate("a", 60), Position(50.0, 10.0, 0.0))

    def test_summary_roundtrip_has_no_source_keys(self):
        text = json.dumps(self.table.centers)
        self.assertEqual(Coverage(json.loads(text)), self.table)
        self.assertNotIn("lower", text)
        self.assertNotIn("main", text)
        rows = [[62, 60, 60], [], [], [], []]
        c = Coverage(rows)
        rows[0][0] = 78
        self.assertEqual(c.centers[0], (60.0, 62.0))

    def test_validation(self):
        for pitch in (False, None, "50", -1, 128, float("nan"), float("inf"), 10**400):
            with self.assertRaises(ValueError):
                self.table.locate("a", pitch)
            with self.assertRaises(ValueError):
                Coverage([[pitch], [], [], [], []])
        for v in (None, "", "N", "ai", "ka"):
            with self.assertRaises(ValueError):
                self.table.locate(v, 50)
        for c in (None, [], [[]] * 5, [[4]] * 6, [1] * 5):
            with self.assertRaises(ValueError):
                Coverage(c)
