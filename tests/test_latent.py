import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import check_latent as bench, latent_data, latent_metrics, train_latent
from utvocal import analysis_v2 as ac, latent as lt
from utvocal.dsp import HOP, SR
from utvocal.v2 import EditableCodec, ModelConfig


class LatentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(125)
        self.p = torch.randn((3, 40, ac.CHANNELS), generator=rng)
        self.p[..., ac.ACTIVE] = 1.
        self.z = torch.randn((3, 10, 24), generator=rng)
        self.config = lt.Config(channels=6, depth=2, width=24)
        self.net = lt.Predictor(self.config)
        self.model = EditableCodec(ModelConfig(width=16, depth=1, encoder_depth=1, latent=24,
                                               tokens_per_block=4, synthesis="anchored"))
        self.codec = SimpleNamespace(model=self.model, device=torch.device("cpu"), checkpoint="dry")

    def test_roundtrip_with_shared_coordinates_and_correlated_channels(self):
        x, z = lt.condition(self.p), lt.frames(self.z)
        z = z.clone()
        z[..., 3] += 1.5*z[..., 4]
        self.assertTrue(torch.equal(lt.frames(lt.pack(z)), z))
        c = self.net.coords
        c.fit(x, z, chunk=17)
        y = c.targets(z)
        a = y.flatten(0, 1)
        torch.testing.assert_close(a.T@a/len(a), torch.eye(6), atol=1.e-5, rtol=1.e-5)
        torch.testing.assert_close(c.codes(y), z)
        torch.testing.assert_close(c.inputs(x).mean((0, 1)), torch.zeros(lt.CONDITIONS), atol=1.e-6, rtol=1.e-6)
        c.fit(x, torch.ones_like(z))
        self.assertTrue(torch.isfinite(c.whiten).all())
        with self.assertRaises(ValueError):
            c.fit(x, z[:, :-1])
        with self.assertRaises(ValueError):
            lt.pack(y[:, :-1])
        with self.assertRaises(ValueError):
            lt.frames(self.z[..., :-1])

    def test_angular_flow_derivative_and_budget(self):
        z = lt.frames(self.z).double()
        noise = z.flip(1)
        t = torch.tensor([0., .5, 1.], dtype=torch.float64)[:, None, None]
        state, v = lt.path(z, noise, t)
        torch.testing.assert_close(state[0], noise[0])
        torch.testing.assert_close(state[-1], z[-1])
        h = 1.e-5
        rate = (lt.path(z, noise, t+h)[0]-lt.path(z, noise, t-h)[0])/(2*h)
        torch.testing.assert_close(rate, v*lt.HALF_PI)
        for solver, n in (("euler", 3), ("midpoint", 4)):
            with patch.object(self.net, "velocity", wraps=self.net.velocity) as call:
                result = self.net.predict(self.p, evaluations=n, solver=solver)
                self.assertEqual(call.call_count, n)
                self.assertEqual(result.shape, z.shape)
        for n in (False, 0, 1, 3, 8.5, 66, None):
            with self.assertRaises(ValueError):
                self.net.predict(self.p, evaluations=n)
        # Make sure the solver integrates with respect to angle, not unit time.
        with patch.object(self.net, "velocity", side_effect=lambda x, state, t: torch.ones_like(state)):
            result = self.net.solve(z, noise, 4)
            torch.testing.assert_close(result-noise, torch.full_like(z, lt.HALF_PI))

    def test_training_pitch_intervention_reload_and_reproducibility(self):
        samples = torch.cat((lt.condition(self.p), lt.frames(self.z)), dim=-1)
        settings = train_latent.Options(steps=5, batch=2, warmup=1)
        alt = self.p.clone()
        alt[..., ac.PITCH] += 1200.
        for kind, n in (("gaussian", 1), ("flow", 2)):
            cfg = dataclasses.replace(self.config, kind=kind)
            def train():
                return train_latent.fit(samples, cfg, settings, "cpu", interval=2)
            net, history = train()
            twin = train()[0]
            self.assertEqual([q["step"] for q in history], [2, 4, 5])
            self.assertGreater(float(net.net[-1].weight.detach().norm()), 0.)
            rng = torch.get_rng_state()
            y = net.predict(self.p, evaluations=n)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(torch.equal(twin.predict(alt, evaluations=n), y))
            self.assertFalse(torch.equal(net.predict(self.p, evaluations=n, seed=17), y))
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)/"test.pt"
                net.save(dest, {"codec":"dry"})
                loaded, _ = lt.Predictor.load(dest, self.codec)
                self.assertTrue(torch.equal(loaded.predict(self.p, evaluations=n), y))
                with self.assertRaises(FileExistsError):
                    net.save(dest, {"codec":"dry"})
                with self.assertRaises(ValueError):
                    lt.Predictor.load(dest, SimpleNamespace(checkpoint="mismatch"))

    def test_measure_texture_at_identical_energy_and_reference_phase(self):
        # Phase inversion is irrelevant to energy, envelope and flatness.
        t = torch.arange(40*HOP)/SR
        x = (.2*torch.sin(2*torch.pi*8800*t))[None]
        changed = (.2*torch.sin(2*torch.pi*9020*t))[None]
        p = self.p[:1]
        p[..., ac.STRENGTH] = 1.
        p[..., ac.PITCH] = 0.
        result, windows = latent_metrics.texture(self.model, x, {"inv":-x, "off":changed}, p)
        self.assertGreater(windows, 0)
        self.assertLess(max(result["inv"].values()), 1.e-4)
        self.assertGreater(result["off"]["upper_harmonics"], .8)
        self.assertGreater(result["off"]["fine_tv"], .8)
        p[..., ac.STRENGTH] = 0.
        scores, n = latent_metrics.texture(self.model, x, {"same":x}, p)
        self.assertNotIn("upper_harmonics", scores["same"])
        self.assertEqual(n, 0)
        groups = latent_metrics.grouped(torch.arange(19.).view(1, 19, 1), 8)
        self.assertEqual(groups.flatten().tolist(), [3.5, 11.5, 17.])

    def test_test_records_do_not_train_or_multiply_denominator(self):
        with self.assertRaises(ValueError):
            latent_data.crops(SimpleNamespace(split="test"), 5)
        p1 = dict(noise=dict(peak=.1, bands_db=3.), test=dict(peak=.4, bands_db=2.))
        p2 = dict(noise=dict(peak=.5, bands_db=1.), test=dict(peak=.8, bands_db=1.))
        row = bench.average([p1, p2])
        self.assertEqual(row["test"], dict(peak=.8, bands_db=1.5))
        item = dict(family="vocalset/test", source="x", windows=0, systems=row)
        with self.assertRaises(ValueError):
            bench.summary([item, item], repeats=10)
        report = bench.summary([item], repeats=10)
        self.assertEqual(report["vocalset"]["n"], 1)
        self.assertEqual(report["vocalset"]["systems"]["test"]["bands_db"]["paired_mean"], -.5)

    def test_store_rejects_an_extra_byte_and_invalid_split(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            x = path/"train.f32"
            matrix = np.zeros((3, 16, lt.CONDITIONS+6), "<f4")
            matrix.tofile(x)
            modules = (lt, latent_data, latent_data.sampling)
            h = latent_data.sha256
            info = dict(format=latent_data.FORMAT, dry=True, channels=6, blocks=4, examples=3,
                        families={"generated/air":3}, sha256=h(x),
                        code={Path(p.__file__).name:h(Path(p.__file__)) for p in modules})
            def write():
                (path/"manifest.json").write_text(json.dumps(info), encoding="utf8")
            write()
            self.assertEqual(latent_data.load(path, dry=True)[1].shape, matrix.shape)
            with x.open("ab") as stream:
                stream.write(b"1")
            with self.assertRaises(ValueError):
                latent_data.load(path, dry=True)
            matrix.tofile(x)
            info.update(families={"generated/paper":3})
            write()
            with self.assertRaises(ValueError):
                latent_data.load(path, dry=True)
