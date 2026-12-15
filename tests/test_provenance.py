import unittest

from utvocal.provenance import check_manifest


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.train = dict(file="a.wav", source="s01", sha256="123", role="train")
        self.val = dict(file="b.wav", source="s02", sha256="456", role="holdout")

    def test_valid_manifest(self):
        check_manifest(dict(sample_rate=48000, clips=[self.train, self.val]))

    def test_reject_overlap_and_mistakes(self):
        for change in ({"source": "s01"}, {"sha256": "123"}, {"file": "A.wav"},
                       {"file": "../a.wav"}, {"role": "typo"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_manifest(dict(sample_rate=48000, clips=[self.train, self.val | change]))
