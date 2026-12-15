import copy
import hashlib
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.pair_residual import compare, matched, report
from experiments.residual_probe import verify_recordings
from utvocal import analysis_v2
from utvocal.pretrain.corpus import BLOCK
from utvocal.pretrain.sampling import Crop


def example():
    keys = ("residual_sc", "wave_sc", "log", "coherence", "normalized_mae", "envelope_2ms", "peak")
    cases = []
    for i in range(4):
        group = "vocalset/female6" if i%2 else "vocalset/male6"
        arms = {k:dict.fromkeys(keys,1.+i) for k in ("full","muted","rolled","noise")}
        cases.append(dict(source=str(i),input_sha256=str(100+i),family=group,style="same",start=i,
                          reference_rms=.01,systems=arms))
    return dict(cases=cases,corpus="corpus",features="features",step=1,config={})


class PairTests(unittest.TestCase):
    def test_replay_includes_context_outside_crop(self):
        x = np.random.default_rng(98).normal(0,.02,(12,BLOCK)).astype(np.float32)
        features = analysis_v2.analyze(x.reshape(-1)).reshape(12,4,-1)
        meta = dict(id="check",start=0,blocks=12,mode="auto",pcm_sha256=hashlib.sha256(x).hexdigest())
        dataset = SimpleNamespace(items=[meta],pcm=x,frames=features)
        crops = [Crop(0,4,4)]
        verify_recordings(dataset,crops)
        features[0,0,0] += 1.
        with self.assertRaisesRegex(ValueError,"controls"):
            verify_recordings(dataset,crops)
        x[-1,-1] += .01
        with self.assertRaisesRegex(ValueError,"PCM"):
            verify_recordings(dataset,crops)

    def test_stratified_pairs(self):
        before = example()
        after = copy.deepcopy(before)
        for i,row in enumerate(after["cases"]):
            row["systems"]["full"]["residual_sc"] -= .25 if i%2 else .75
        data = compare(before,after,repeats=100)["vocalset"]
        self.assertEqual(data["families"],2)
        diff = data["metrics"]["residual_sc"]
        self.assertEqual(diff["paired_mean"],-.5)
        self.assertEqual(diff["bootstrap_95"],[-.5,-.5])
        self.assertEqual(diff["lower"],4)

    def test_panel_changes(self):
        ref = example()
        for field in ("source","input_sha256","family","start","style","reference_rms"):
            other = example()
            other["cases"][0][field] = 42
            with self.assertRaises(ValueError):
                matched(ref,other)
        other = example()
        other["cases"][0]["systems"]["noise"]["wave_sc"] += .2
        with self.assertRaises(ValueError):
            matched(ref,other)
        for row in ref["cases"]:
            row.pop("input_sha256")
        other = copy.deepcopy(ref)
        other["features"] = "unknown"
        with self.assertRaises(ValueError):
            report({"ref":ref,"new":other},"ref")
        ref["cases"].append(ref["cases"][0])
        with self.assertRaises(ValueError):
            matched(ref,ref)


if __name__ == "__main__":
    unittest.main()
