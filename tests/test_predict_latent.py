from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments import predict_latent as prior, residual_probe
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR
from utvocal.pretrain.sampling import Sampler
from utvocal.v2 import EditableCodec,ModelConfig


def panel():
    t = np.arange(8*960)/SR
    rng = np.random.default_rng(78)
    audio,controls,items = [],[],[]
    for j in range(6):
        x = (.1*np.sin(2*np.pi*(180+j*60)*t)+rng.normal(0,.01,len(t))).astype(np.float32)
        audio.append(x.reshape(-1,960))
        controls.append(ac.analyze(x).reshape(8,4,-1))
        is_train = j<4
        items.append(dict(split="train" if is_train else "valid",start=8*j,blocks=8,
                          rail_fraction=0.,style="clean",source_sha256="sample-"+str(j),
                          family="vocalset/train" if is_train else "vocalset/held"))
    store = dict(items=items),np.concatenate(audio),np.concatenate(controls)
    return tuple(Sampler(*store,seed=37,blocks=6,split=k) for k in ("train","valid"))


class LatentPredictionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_label_order_and_standardization(self):
        z = torch.arange(24,dtype=torch.float32).reshape(2,2,6)
        with self.assertRaises(ValueError):
            prior.labels(z)
        y = z.reshape(2,1,12)
        torch.testing.assert_close(prior.labels(y),z.reshape(2,4,3))
        x = torch.zeros(4,3,2)
        x[:,:,1] = torch.arange(3)
        mu,sd = prior.stats(x)
        torch.testing.assert_close(mu,torch.tensor([0.,1.]))
        self.assertTrue((sd>0).all())
        self.assertAlmostEqual(float(sd[1]),np.sqrt(2/3),places=5)

    def test_no_validation_training_and_matched_baselines(self):
        train,valid = panel()
        torch.manual_seed(27)
        model = EditableCodec(ModelConfig(width=24,depth=1,encoder_depth=1,
                                           tokens_per_block=4,latent=32,synthesis="anchored"))
        codec = SimpleNamespace(device=torch.device("cpu"),model=model.eval())
        with self.assertRaises(ValueError):
            prior.draw_crops(valid,8)
        self.assertEqual(prior.draw_crops(train,8),prior.draw_crops(train,8))
        examples = prior.draw_crops(train,8)
        x,z = prior.encode(codec,train,examples)
        self.assertEqual(z.shape,(8,24,8))
        net,history = prior.fit(x,z,steps=8,batch=2,seed=614)
        self.assertEqual(history[-1]["step"],8)
        self.assertTrue(all(v.grad is None for v in model.parameters()))
        crops = list(prior.fixed_panel(valid,4))
        rows = prior.assess(codec,net,valid,crops)
        ref = residual_probe.assess(codec,valid,crops)
        with self.assertRaises(ValueError):
            prior.assess(codec,net,train,examples)
        with self.assertRaises(ValueError):
            prior.encode(codec,valid,crops)
        for a,b in zip(rows,ref,strict=True):
            self.assertEqual(a["input_sha256"],b["input_sha256"])
            for key in ("residual_sc","wave_sc","normalized_mae"):
                self.assertAlmostEqual(a["systems"]["oracle"][key],b["systems"]["full"][key],places=6)
                self.assertAlmostEqual(a["systems"]["muted"][key],b["systems"]["muted"][key],places=6)
        stats = prior.summarize(rows)["vocalset"]
        self.assertEqual(stats["n"],2)
        self.assertEqual(stats["arms"]["population"]["r2_mse"],0.)
        self.assertEqual(stats["arms"]["oracle"]["r2_std_mse"],1.)


if __name__=="__main__":
    unittest.main()
