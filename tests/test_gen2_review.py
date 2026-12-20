"""An alias never grants permission to emit a breath event."""

import unittest
from dataclasses import replace

from utvocal.gen2 import events, review


class TestReview(unittest.TestCase):
    def test_ordinary_groups_keep_register_and_effort_independent(self):
        parse = lambda text: ("ra", "a") if text == "a ra" else None
        groups = [
            review.Group("main", prefix="L ", suffix="_A4", layer="A4", effort=-1.0),
            review.Group("second", suffix="_C4", layer="C4"),
        ]
        weak = review.suggest("L a ra_A4", groups, parse)
        self.assertEqual(weak, review.Assignment("voice", "main", "ra", "A4", "a", -1.0))
        self.assertEqual(review.suggest("a ra_C4", groups, parse).voice, "second")
        for alias in ("breath_C4", "L a ra", "a ra", "R_A4"):
            self.assertEqual(review.suggest(alias, groups, parse), review.Assignment("exclude"))
        self.assertEqual(review.suggest("a ra", [review.Group("main")], parse).syllable, "ra")

    def test_ordinary_groups_reject_ambiguity(self):
        with self.assertRaises(ValueError):
            review.suggest(
                "ra_A4",
                [review.Group("main", suffix="_A4"), review.Group("other", suffix="_A4")],
                lambda _: ("ra", None),
            )
        self.assertIsNone(review.Group("main", prefix="ab", suffix="bc").strip("abc"))
        for fields in [
            {"voice": ""},
            {"voice": "ok", "prefix": None},
            {"voice": "ok", "suffix": "bad\n"},
            {"voice": "ok", "effort": 1.5},
        ]:
            with self.assertRaises(ValueError):
                review.Group(**fields)

    def test_oto_uses_sample_boundaries(self):
        self.assertEqual(review.interval(48000, 48000, 125.0, 100.0), (6000, 43200))
        self.assertEqual(review.interval(48000, 48000, 125.0, -100.0), (6000, 10800))
        self.assertEqual(review.interval(1000, 44100, 1.0, -21.676), (44, 1000))
        self.assertEqual(review.interval(44100, 44100, 0.0, 0.0), (0, 44100))

    def test_oto_rejects_real_overrun_and_empty_crops(self):
        for params in (
            (48000, 48000, 0.0, -1000.02),
            (1000, 48000, 0.0, -21.0),
            (48000, 48000, 0.0, -0.001),
            (48000, 48000, -0.001, 0.0),
            (48000, 48000, 500.0, 500.0),
            (0, 1, 0, 0),
            (True, 1, 0, 0),
            (1000, 0, 0, 0),
            (1000, 48000, float("nan"), 0.0),
            (1000, 48000, 0.0, float("inf")),
        ):
            with self.assertRaises(ValueError):
                review.interval(*params)

    def setUp(self):
        first = review.Entry("file", "- ra", 10, 1300, 32, -5, 14)
        second = replace(first, alias="a R", start=1200, stop=2200)
        last = replace(first, alias="air", clip="other")
        self.rows = first, second, last
        self.mapped = {
            first.uid: review.Assignment("voice", "v", "ra", layer="upper", context="-"),
            second.uid: review.Assignment("tail_exhale", "v", variant="soft"),
            last.uid: review.Assignment("exclude"),
        }

    def test_review_protects_unknown_and_special_entries(self):
        a, b, c = self.rows
        r = review.Review(self.rows, self.mapped)
        visits = []

        def analyze(entry):
            visits.append(entry.uid)
            return 56.0, [0.0] * 48

        profile, rejected = r.extract(analyze)
        self.assertEqual(rejected, ())
        self.assertEqual(visits, [a.uid])
        self.assertEqual(list(profile.takes), [a.uid])
        self.assertIsNone(profile.takes[a.uid].effort)
        self.assertEqual(profile.takes[a.uid].layer, "upper")
        tail = events.Breath(events.Kind.TAIL, 1300, 2000, anchor=0, variant="soft")
        self.assertIs(r.special("v", tail), b)
        self.assertIsNone(r.special("v", replace(tail, variant=None)))
        for event in [
            replace(tail, kind=events.Kind.INHALE, anchor=None),
            replace(tail, variant="other"),
            None,
        ]:
            with self.assertRaises(ValueError):
                r.special("v", event)
        with self.assertRaises(ValueError):
            r.special("other", tail)
        self.mapped[c.uid] = review.Assignment("inhale", "v", variant="soft")
        self.assertNotEqual(review.Review(self.rows, self.mapped).revision, r.revision)
        self.assertEqual(r.assignments[c.uid].role, "exclude")

    def test_review_is_order_independent_and_rejects_stale_ids(self):
        a, b, c = self.rows
        r = review.Review(self.rows, self.mapped)
        self.assertEqual(review.Review(reversed(self.rows), self.mapped).revision, r.revision)
        row = dict(
            alias="- ra",
            start_sample=10,
            end_sample=1300,
            consonant_ms=32.0,
            preutterance_ms=14.0,
            overlap_ms=-5.0,
        )
        self.assertEqual(review.Entry.from_oto("file", row).uid, a.uid)
        for entries in [(a, a, b, c), (a, b), (replace(a, stop=1301), b, c)]:
            with self.assertRaises(ValueError):
                review.Review(entries, self.mapped)
        self.mapped[c.uid] = self.mapped[b.uid]
        with self.assertRaises(ValueError):
            review.Review(self.rows, self.mapped)
        for role, kwargs in [
            ("voice", {}),
            ("exclude", dict(voice="v")),
            ("inhale", dict(voice="v", variant="a", effort=1.0)),
            ("tail_exhale", dict(voice="v")),
            ("unconfirmed", {}),
        ]:
            with self.assertRaises(ValueError):
                review.Assignment(role, **kwargs)

    def test_per_entry_override_and_unstable_sample(self):
        a, b, c = self.rows
        self.mapped[c.uid] = review.Assignment("voice", "v", "mi", effort=1.0)
        r = review.Review(self.rows, self.mapped)
        profile, rejected = r.extract(lambda x: None if x is a else (62.0, [0.0] * 48))
        self.assertEqual(rejected, (a.uid,))
        self.assertEqual(profile.takes[c.uid].effort, 1.0)
        self.assertEqual(set(profile.takes), {c.uid})


if __name__ == "__main__":
    unittest.main()
