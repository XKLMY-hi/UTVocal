"""Offline CPU checks. No external recordings needed."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from prepare_phase0 import SR, prepare, synthetic
from train_codec import Pilot, analyze, evaluate, loss_fn, read_set


class CodecTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)

    def test_analysis(self):
        silence = analyze(np.zeros(SR, dtype=np.float32))
        self.assertEqual(silence.shape, (200, 25))
        self.assertTrue(np.isfinite(silence).all())
        self.assertFalse(silence[:, -1].any())
        tone = np.sin(2*np.pi*440*np.arange(SR)/SR)
        params = analyze(tone)
        self.assertTrue(params[5:-5, -1].all())
        self.assertLess(np.abs(params[5:-5, -2]).max(), 5)
        with self.assertRaises(ValueError):
            analyze(tone[:-1])

    def test_backward(self):
        x = torch.tensor(next(synthetic()), dtype=torch.float32).unsqueeze(0)
        p = torch.from_numpy(analyze(x[0].numpy())).unsqueeze(0)
        model = Pilot()
        cond, tone, noise = model.prepare(x, p)
        z = model.encode(x, cond)
        self.assertEqual(z.shape, (1, 25, 32))
        y = model.decode(z, cond, tone, noise)
        self.assertEqual(x.shape, y.shape)
        loss_fn(y, x).backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_manifest_and_repeatability(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prepare(folder)
            data = read_set(folder, "cpu")
            model = Pilot()
            state = torch.get_rng_state()
            first = evaluate(model, data)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(first, evaluate(model, data))
            (folder / "synth.wav").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                read_set(folder, "cpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
