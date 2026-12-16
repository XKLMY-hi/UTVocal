"""Paired vowel counts retain rejections and all repeated observations."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import svs_register_replay as replay


class RegisterReplayTest(unittest.TestCase):
    def test_paired_changes_preserve_rejections_and_repeated_cells(self):
        y = np.array([0,0,0,0,1,1,1,2,3,4])
        a = np.array([0,0,0,5,1,2,5,3,1,4])
        b = np.array([2,2,0,0,5,1,1,5,1,4])
        full = replay.counts(y,a,b)
        by_part = replay.counts(y[:3],a[:3],b[:3])+replay.counts(y[3:],a[3:],b[3:])
        np.testing.assert_array_equal(full,by_part)
        result = replay.summarize(full)
        self.assertEqual(result["lost"],[2,1,0,0,0])
        self.assertEqual(result["gained"],[1,2,0,0,0])
        for key,labels in (("first",a),("last",b)):
            self.assertEqual(result[key]["hit"],int((labels==y).sum()))
            self.assertEqual(result[key]["total"],len(y))
            self.assertEqual(result[key]["rejected"],int((labels==5).sum()))

    def test_reject_invalid_targets_and_unequal_pairing(self):
        valid = np.array([0,1])
        for bad in ([-1,2],[6,0],[1.0,2.0],[1],[[1,2]]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                replay.counts(valid,valid,np.array(bad))
        with self.assertRaises(ValueError):
            replay.counts(np.array([0,5]),valid,valid)

    def test_reuse_one_spectrum_for_both_template_keys(self):
        class Engine:
            def synthesize(self,p):
                return np.zeros(960,np.float32)
        gallery = np.arange(128)
        with patch.object(replay.ac,"analyze",return_value=None) as analyze, \
                patch.object(replay.bench.panel.diag,"features",return_value=(None,None)), \
                patch.object(replay.bench.panel.diag,"retrieve",side_effect=lambda a,b,c:c):
            first,last = replay.classify(Engine(),None,(),gallery,np.array([45,67]),-12)
            analyze.assert_called_once()
            np.testing.assert_array_equal(first,[45,67])
            np.testing.assert_array_equal(last,[33,55])
            with self.assertRaises(ValueError):
                replay.classify(Engine(),None,(),gallery,np.array([11]),-12)

    def test_require_validation_and_corresponding_models(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d)/name for name in ("a","b")]
            reports = []
            for p in paths:
                p.mkdir()
                model = p/replay.bench.artifact.MANIFEST
                model.write_text(p.name,encoding="utf8")
                reports.append(dict(split="valid",renderer="svs",pitch="model",independent_score=True,
                                    reference_pitch_supplied=False,model=replay.sha256(model),
                                    script=replay.sha256(Path(replay.bench.__file__)),source="shared"))
            replay.check_pair(paths,reports)
            with self.assertRaises(ValueError):
                replay.check_pair(paths,reports[::-1])
            for bad in (dict(split="test"),dict(reference_pitch_supplied=True),dict(source="other")):
                with self.subTest(bad=bad),self.assertRaises(ValueError):
                    replay.check_pair(paths,[reports[0],dict(reports[1],**bad)])
