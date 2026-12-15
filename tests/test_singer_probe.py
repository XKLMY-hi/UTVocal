from dataclasses import replace
import unittest

import numpy as np
import torch

from experiments import singer_data as ds, reference_cases as cases, singer_probe as probe
from utvocal import singer_prior as sp
from tests.test_singer_prior import mock_panel


def long_panel(split):
    base = mock_panel(split)
    offsets = np.clip(np.arange(len(sp.NOTES))-2, 6, 9)
    # Complete high octave, no low-register observations.
    x = base.values[:, :, :, offsets].copy()
    n = np.zeros_like(base.count)
    n[..., 6:11, :] = 1
    return replace(base, count=n, values=x*n[..., None])


class SingerProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.training = long_panel("train")
        self.target = long_panel("test")
        a, b = cases.means(self.training, "source")
        gains = cases.fit_gains(cases.Design(self.training, a, b))
        self.design = cases.Design(self.target, a, b)
        self.prior = sp.SingerPrior(a, b, gains, sp.FrequencyFilter())

    def test_balanced_octave_and_probes_exclude_query_truth(self):
        x, info = probe.representations(self.target, self.prior)
        self.assertFalse(info["omitted"])
        self.assertEqual(set(info["selected"].values()), {66})
        self.target.query[:] = 500.
        other, _ = probe.representations(self.target, self.prior)
        for key in x:
            np.testing.assert_array_equal(x[key], other[key])
        self.target.count[2, 0, 0, 6, 1] = 0
        self.assertEqual(probe.balanced(self.target)[2], [self.target.names[2]])
        with self.assertRaises(ValueError):
            probe.probe(self.training, self.training, self.prior)

    def test_readout_can_detect_pitch_and_constant_is_null(self):
        x = np.tile(probe.LABELS, 10)[:, None]
        for name in ("linear", "rbf"):
            perfect = probe.readout(x, x[:10], name)
            self.assertGreater(perfect["r2"], .98)
            self.assertGreater(perfect["r2"], perfect["null_r2_p95"])
            zero = probe.readout(0.*x, 0.*x[:10], name)
            self.assertAlmostEqual(zero["r2"], 0.)
            self.assertAlmostEqual(zero["mae_semitones"], 3.6)
        with self.assertRaises(ValueError):
            probe.readout(x, x[:11], "linear")

    def test_fixed_register_and_paired_prompts(self):
        repeated = probe.multilayer(self.design, self.prior, self.training, 4)
        self.assertAlmostEqual(repeated["macro"]["single_learned"]["mae_db"],
                               cases.evaluate(self.design, self.prior.gains, self.prior.model)
                               ["4"]["macro"]["learned"]["mae_db"])
        prompt = np.array([[1., 1.], [1., -1.]])
        ordinary = -prompt
        m = probe.controlled(prompt, ordinary, prompt, ordinary)
        self.assertEqual(m["paired_win"], 1.)
        self.assertAlmostEqual(m["direction_cosine"], 1.)
        self.assertEqual(probe.controlled(ordinary, ordinary, prompt, ordinary)["paired_win"], .5)
        pairs = probe.swap(self.design, self.prior, 4)
        self.assertGreaterEqual(len(pairs["pairs"]), 4)
        self.assertEqual(pairs["macro"]["population"]["correct"], .5)
        self.assertGreater(pairs["macro"]["scalar"]["correct"], .5)

    def test_single_file_does_not_require_hidden_vowel(self):
        tracks, rows = [], []
        for j, singer in enumerate(self.target.names):
            for i in range(4):
                tracks.append(dict(singer=singer, task="arpeggios", style="slow_piano",
                                   vowel=sp.VOWELS[i], source=f"{j}-{i}"))
                for t in range(6, 11):
                    rows.append(dict(track=len(tracks)-1, anchor=sp.NOTES[t], midi=sp.NOTES[t],
                                     value=self.target.support[j, t, i].tolist()))
        info = dict(tracks=tracks, rows=rows)
        out = probe.one_waveform(info, self.design, self.prior, self.training, 4)
        self.assertEqual(out["macro"]["scalar"]["queries"], 5*4*len(self.target.names))
        with self.assertRaises(ValueError):
            probe.one_waveform(info, self.design, self.prior, self.training, 5)
