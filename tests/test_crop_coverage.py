from dataclasses import replace
import unittest

import numpy as np

from experiments.crop_coverage import plan
from utvocal.pretrain.runner import Recipe
from utvocal.pretrain.sampling import Sampler
from utvocal.v2 import ModelConfig


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.recipe = Recipe(ModelConfig(),"smoke",8,2,5,2,2,2,2,accumulate=2)
        self.meta = dict(synthetic_only=True,blocks=62,items=[
            dict(family="generated/air",split="train",rail_fraction=0.,blocks=15,start=0),
            dict(family="generated/check",split="valid",rail_fraction=0.,blocks=16,start=15),
            dict(family="generated/air",split="train",rail_fraction=0.,blocks=10,start=31),
            dict(family="generated/air",split="train",rail_fraction=.002,blocks=21,start=41)])

    def test_matches_direct_counts(self):
        reports = list(plan(self.meta,self.recipe,[1,7]))
        self.assertEqual([s["step"] for s in reports],[1,7,8])
        direct = np.zeros(62,int)
        sampler = Sampler(self.meta,None,None,seed=self.recipe.seed,blocks=5,split="train")
        for i in range(16):
            for crop in sampler.batch(i+1,2):
                direct[crop.start:crop.start+crop.size] += 1
        include = np.concatenate([direct[:15],direct[31:41]])
        self.assertEqual(direct.sum(),include.sum())
        actual = reports[-1]["groups"]["all"]
        self.assertEqual(actual["items"],2)
        self.assertEqual(actual["crops"],32)
        self.assertEqual(actual["sampled_seconds"],include.sum()*.02)
        self.assertEqual(actual["covered_seconds"],np.count_nonzero(include)*.02)
        self.assertEqual(actual["quantiles"],np.percentile(include,[0,5,25,50,75,95,100]).tolist())

    def test_skip_positions_dont_change_schedule(self):
        a = list(plan(self.meta,self.recipe,[]))[-1]
        b = list(plan(self.meta,self.recipe,[1,2,5,8]))[-1]
        self.assertEqual(a,b)
        # The same sequence of microbatches is independent of optimizer grouping.
        c = list(plan(self.meta,replace(self.recipe,steps=16,accumulate=1),[]))[-1]
        self.assertEqual(c["sha256"],a["sha256"])
        self.assertEqual(c["groups"],a["groups"])
        with self.assertRaises(ValueError):
            list(plan(self.meta,self.recipe,[9]))
