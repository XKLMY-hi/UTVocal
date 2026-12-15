import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.prepare_phase0 import prepare
from experiments.train_codec import main
from utvocal.provenance import sha256


class TrainTests(unittest.TestCase):
    def test_resume_and_fork(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            data = folder / "data"
            prepare(data)

            def run(name, steps, *extra):
                out = folder / name
                main(["--data", str(data), "--out", str(out), "--steps", str(steps),
                      "--wave-weight", "3", "--band-weight", ".14", *extra])
                return torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)

            uninterrupted = run("full", 2)
            run("split", 1)
            checkpoint = folder / "split" / "checkpoint.pt"
            with self.assertRaisesRegex(ValueError, "original lr"):
                run("split", 2, "--resume", str(checkpoint), "--lr", ".002")
            resumed = run("split", 2, "--resume", str(checkpoint))
            self.assertEqual(uninterrupted["history"], resumed["history"])
            for key, value in uninterrupted["model"].items():
                self.assertTrue(torch.equal(value, resumed["model"][key]), key)
            fork = run("fork", 1, "--init-from", str(checkpoint), "--lr", ".0002")
            self.assertEqual(fork["parent"], sha256(checkpoint))
            self.assertEqual(fork["step"], 1)
            self.assertEqual(fork["history"][0]["scores"], resumed["history"][-1]["scores"])
