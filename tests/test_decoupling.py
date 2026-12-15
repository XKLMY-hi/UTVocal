import unittest

import numpy as np
import torch

from experiments.factorial_pitch import (
    PEAKS, TILTS, analyze_group, centered, fixture, measure_lines, response,
)
from experiments.latent_probe import cross_fit
from experiments.vowel_probe import (
    octave_error, pack_envelope, read_envelope, templates,
)
from experiments.vowel_swap import pitch_inputs, transfer
from utvocal.harmonics import HarmonicHead


class DecouplingTests(unittest.TestCase):
    def test_pitch_swap_freezes_other_controls(self):
        p = torch.arange(5*4*25).reshape(5, 4, 25)
        z = torch.arange(5*32).reshape(5, 1, 32)
        for name, (a, code) in pitch_inputs(p, z, 2).items():
            expected = p[2:3].expand_as(p).clone()
            if name in ("A", "AZ"):
                expected[..., 3:19] = p[..., 3:19]
            elif name == "source_f0":
                expected[..., 23] = p[..., 23]
            elif name == "all":
                expected = p
            torch.testing.assert_close(a, expected)
            torch.testing.assert_close(code, z if name in ("Z", "AZ", "all") else z[2:3].expand_as(z))

    def test_frozen_grid_quantization_and_octaves(self):
        orders = torch.arange(1, 41).float()
        hz = torch.full((1, 12, 1), 160.)
        logs = (-orders/6).expand(1, 12, 40)
        code = pack_envelope(logs, hz, torch.ones_like(hz))
        self.assertEqual(code.shape, (1, 3, 40))
        self.assertEqual(code.dtype, torch.uint8)
        expected = logs-logs[..., :1]
        restored = read_envelope(code, hz, orders)
        torch.testing.assert_close(restored, expected, atol=.019, rtol=0.)
        for pitch in (185., 327., 500.):
            f = torch.full_like(hz, pitch)
            high = read_envelope(code, 2*f, orders)
            low = read_envelope(code, f, orders)
            torch.testing.assert_close(high[..., :20], low[..., 1::2])
        silence = pack_envelope(logs, hz, torch.zeros_like(hz))
        self.assertEqual(silence.count_nonzero().item(), 0)

    def test_common_frequency_error_excludes_gain_not_shape(self):
        x = np.arange(1, 41, dtype=float)[None, :]
        profiles = {-1200: x*.5+2, 0:x, 1200:2*x-3}
        self.assertEqual(octave_error(profiles, 250), {"-1200":0., "1200":0.})
        profiles[1200][0, 0] += 2
        self.assertGreater(octave_error(profiles, 250)["1200"], 0)

    def test_refactor_preserves_oscillator(self):
        torch.set_num_threads(2)
        head = HarmonicHead()
        detail = torch.randn(1, 8, 167)
        target = torch.ones(1, 8, 1)*-920
        strength = torch.ones_like(target)
        level = strength*.1
        amp = head(detail, target)
        for phase in (None, (torch.ones_like(amp), torch.zeros_like(amp))):
            a = head.oscillator(detail, target, strength, level, phase)
            b = head.synthesize_partials(amp, target, strength, level, phase)
            torch.testing.assert_close(a, b, rtol=0., atol=0.)

    def test_ground_truth_filter_and_pitch_dependence(self):
        hz = np.arange(220, 4001, 220)
        audio = fixture(220, PEAKS[0], TILTS[0], 17)
        theoretical = centered(response(hz, PEAKS[0], TILTS[0]))
        for bands in (False, True):
            np.testing.assert_allclose(measure_lines(audio, hz, bands=bands),
                                       theoretical, atol=.002)
        truth = np.array([[centered(response(hz, peaks, tilt)) for tilt in TILTS] for peaks in PEAKS])
        truth = np.tile(truth[:, :, None, None, :], (1, 1, 2, 5, 1))
        exact = analyze_group(truth, truth, hz)
        self.assertAlmostEqual(exact["source_sd_db"], 0.)
        self.assertAlmostEqual(exact["tilt_gain"], 1.)
        broken = truth.copy()
        broken[:, :, :, 0, :] *= .2
        self.assertGreater(analyze_group(broken, truth, hz)["source_sd_db"], .1)
        collapsed = analyze_group(np.zeros_like(truth), truth, hz)
        self.assertEqual(collapsed["source_sd_db"], 0.)
        self.assertEqual(collapsed["tilt_gain"], 0.)
        self.assertGreater(collapsed["shape_contrast_error_db"], 1.)

    def test_cross_fit_excludes_held_group(self):
        features = np.arange(8.)[:, None]
        y = np.arange(8.)
        groups = np.repeat(np.arange(4), 2)
        first, _ = cross_fit(features, y, groups)
        y[:2] += 1000
        second, _ = cross_fit(features, y, groups)
        np.testing.assert_array_equal(first[:2], second[:2])
        with self.assertRaises(ValueError):
            cross_fit(features, y, np.zeros(8))

    def test_transfers_and_margins(self):
        x = np.eye(5)
        y = x[::-1].copy()
        y[2] = x[3]
        np.testing.assert_allclose(transfer(x, y, x, x+(y-x)*.7), .7)
        with self.assertRaises(ValueError):
            transfer(x, x, x, y)
        z = templates({"V":x, "k":x, "s":np.zeros_like(x)})
        self.assertTrue(min(z["k"]["margin"]) > 0)
        self.assertEqual(z["s"]["pred"], [-1]*5)
