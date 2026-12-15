import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.train_harmonics import objective, prepare
from utvocal.codec import Pilot, analyze
from utvocal.dsp import SR
from utvocal.harmonics import FORMAT, PARTIALS, HarmonicHead, sample_bins
from utvocal.inference import LocalCodec


class HarmonicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.base = cls.root/"pilot.pt"
        cls.head = cls.root/"head.pt"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(74)
            torch.save({"model": Pilot().state_dict()}, cls.base)
            head = HarmonicHead()
            with torch.no_grad():
                for param in head.parameters():
                    param.zero_()
            # Predict a fixed smooth 1/k^1.5 spectrum, independent of test audio.
            cls.old = LocalCodec(cls.base)
            torch.save(dict(format=FORMAT, parent=cls.old.checkpoint, model=head.state_dict()),
                       cls.head)
        # Random parent weights have no meaningful phase. Test the oscillator alone.
        cls.codec = LocalCodec(cls.base, pitch_head=cls.head, lock_phase=False)
        cls.audio = (.3*np.sin(2*np.pi*240*np.arange(SR)/SR)).astype(np.float32)
        cls.packet = cls.old.encode(cls.audio)

    def test_edits_and_packet_reuse(self):
        before = self.packet.frames.copy()
        state = torch.get_rng_state()
        a = self.codec.decode(self.packet, shift_cents=200)
        b = self.codec.decode(self.packet, shift_cents=np.full(200, 200))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(before, self.packet.frames)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        curve = np.r_[np.full(100, -200), np.full(100, 200)]
        edited = track(self.codec.decode(self.packet, shift_cents=curve))
        # Edits are relative to the encoded F0, which uses integer sample lags.
        cents = 1200*np.log2(edited/440) - np.median(before[:, 23])
        self.assertAlmostEqual(np.median(cents[5:40]), -200, delta=2)
        self.assertAlmostEqual(np.median(cents[-40:-5]), 200, delta=2)

    def test_unpitched_and_padding(self):
        x = np.random.default_rng(5).normal(0, .1, 9901)
        codec = LocalCodec(self.base, pitch_head=self.head)
        packet = codec.encode(x)
        params = packet.frames.copy()
        params[:, 24] = 0
        packet = replace(packet, frames=params)
        y = codec.decode(packet, shift_cents=np.full(42, 100.))
        np.testing.assert_array_equal(self.old.decode(packet), y)
        self.assertEqual(len(y), len(x))
        for n in [1, 240, 241, 960, 961]:
            silence = codec.encode(np.zeros(n))
            np.testing.assert_array_equal(codec.decode(silence, shift_cents=400), np.zeros(n))

    def test_reject_invalid_edits_and_wrong_model(self):
        for bad in [np.nan, np.inf, 1201, -1300, np.zeros(201), np.zeros((200, 1))]:
            with self.assertRaises(ValueError):
                self.codec.decode(self.packet, shift_cents=bad)
        with self.assertRaisesRegex(ValueError, "require a pitch head"):
            self.old.decode(self.packet, shift_cents=100)
        path = self.root / "wrong.pt"
        torch.save(dict(parent="wrong", format=FORMAT), path)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            LocalCodec(self.base, pitch_head=path)

    def test_phase_lock_and_gain(self):
        codec = LocalCodec(self.base, pitch_head=self.head)
        model = codec.model
        x = torch.from_numpy(self.audio)[None]
        params = torch.from_numpy(self.packet.frames)[None]
        spectrum = model.spectrum(x)
        with torch.no_grad():
            y = codec.head.render(model, spectrum, params, torch.zeros(1, 1, 1), lock_phase=True)
            up = codec.head.render(model, spectrum, params, torch.full((1, 1, 1), 200.), lock_phase=True)
        self.assertGreater(np.corrcoef(y.numpy()[0], self.audio)[0, 1], .85)
        shift = 1200*np.log2(track(up.numpy()[0])/240)
        self.assertAlmostEqual(np.median(shift), 200, delta=2)
        original = codec.decode(self.packet)
        quiet = codec.decode(self.packet, gain_db=-3)
        np.testing.assert_allclose(quiet, original * 10**(-3/20), atol=1e-7)
        varied = codec.decode(self.packet, gain_db=np.r_[np.zeros(100), np.full(100, -3)])
        np.testing.assert_array_equal(varied[:23000], original[:23000])
        np.testing.assert_allclose(varied[-23000:], quiet[-23000:], atol=1e-7)
        for gain in (np.nan, 25, np.zeros(199)):
            with self.assertRaises(ValueError):
                codec.decode(self.packet, gain_db=gain)

    def test_time_varying_targets_and_gradient(self):
        values = torch.tensor([[[1., 2.], [3., 7.]]])
        idx = torch.tensor([[[-1., .5, 2.], [-1., .5, 2.]]])
        torch.testing.assert_close(sample_bins(values, idx),
                                   torch.tensor([[[1., 1.5, 2.], [3., 5., 7.]]]))
        head = HarmonicHead()
        x = torch.from_numpy(self.audio)[None]
        params = torch.from_numpy(analyze(self.audio))[None]
        batch = prepare(self.old.model, head, x, params)
        shift = torch.tensor([[[100.]]])
        loss = objective(head, batch, shift)
        loss.backward()
        for param in head.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertFalse(any(p.grad is not None for p in self.old.model.parameters()))

    def test_teacher_uses_each_frame(self):
        class IdealPredictor:
            orders = torch.arange(1, PARTIALS+1).float()

            def __call__(self, detail, cents):
                return detail

        target = torch.zeros(1, 2, PARTIALS)
        target[0, 1, 0] = 3
        cents = torch.zeros(1, 2, 1)
        shift = torch.zeros(1, 1, 1)
        batch = target, cents, torch.ones_like(cents), target
        self.assertAlmostEqual(objective(IdealPredictor(), batch, shift).item(), 0.)
