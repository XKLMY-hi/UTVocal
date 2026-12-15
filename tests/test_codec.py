import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from utvocal.codec import Pilot
from utvocal.__main__ import main
from utvocal.inference import LocalCodec, Packet, load_audio
from utvocal.losses import band_loss


class CodecAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        weights = cls.folder / "model.pt"
        torch.save({"model": Pilot().state_dict()}, weights)
        cls.codec = LocalCodec(weights)

    def test_round_trip_without_waveform(self):
        x = np.random.default_rng(4).normal(0, .1, 48901).astype(np.float32)
        path = self.folder / "features.npz"
        packet = self.codec.encode(x)
        packet.save(path)
        with self.assertRaises(FileExistsError):
            packet.save(path)
        state = torch.get_rng_state()
        y = self.codec.decode(Packet.load(path))
        self.assertEqual(len(y), len(x))
        self.assertEqual(packet.z.shape, (51, 32))
        np.testing.assert_array_equal(y, self.codec.decode(packet))
        self.assertFalse(np.array_equal(y, self.codec.decode(packet, seed=11)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_silence_and_partial_frames(self):
        for length in (1, 959, 960, 961, 12345):
            x = np.zeros(length, dtype=np.float32)
            packet = self.codec.encode(x)
            np.testing.assert_array_equal(self.codec.decode(packet), x)

    def test_reject_invalid_inputs(self):
        for x in (np.array([]), np.array([np.inf]), np.zeros((1000, 2))):
            with self.assertRaises(ValueError):
                self.codec.encode(x)
        packet = self.codec.encode(np.zeros(1234))
        for bad in (replace(packet, checkpoint="foreign"), replace(packet, samples=0),
                    replace(packet, z=packet.z[:1]), replace(packet, frames=packet.frames * np.nan)):
            with self.assertRaises(ValueError):
                self.codec.decode(bad)

    def test_stereo_rate(self):
        path = self.folder / "stereo.wav"
        sf.write(path, np.ones((44100, 2)) * [.25, .5], 44100)
        x = load_audio(path)
        self.assertEqual(x.shape, (48000,))
        self.assertAlmostEqual(float(x[100:-100].mean()), .375, places=4)

    def test_voicebank_to_packet_to_audio(self):
        bank = self.folder / "bank"
        bank.mkdir()
        x = np.zeros(44100)
        x[4410:26460] = .25
        sf.write(bank / "source.wav", x, 44100)
        (bank / "oto.ini").write_bytes("source.wav=a か_D4,100,20,-500,15,-10".encode("cp932"))
        (bank / "prefix.map").write_text("D4\t\t_D4", encoding="utf-8")
        features = self.folder / "entry.npz"
        restored = self.folder / "entry.wav"
        args = ["--checkpoint", str(self.folder / "model.pt")]
        main(["encode", str(bank), str(features), "--alias", "a か", "--note", "D4", *args])
        packet = Packet.load(features)
        self.assertEqual(packet.samples, 24000)
        np.testing.assert_allclose(np.exp(5*packet.frames[1:-1, 0]), .25, atol=.001)
        main(["decode", str(features), str(restored), *args])
        audio, rate = sf.read(restored, dtype="float32")
        self.assertEqual(rate, 48000)
        np.testing.assert_array_equal(audio, self.codec.decode(packet))
        self.assertEqual(len(list(bank.iterdir())), 3)

    def test_band_loss_timing_and_silence(self):
        silent = torch.zeros(1, 9600)
        prediction = silent.clone().requires_grad_()
        loss = band_loss(prediction, silent)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        attack = silent.clone()
        attack[0, 1200:1800] = torch.sin(torch.arange(600) * (2*np.pi*8000/48000))
        self.assertGreater(band_loss(attack.roll(3000, 1), attack).item(), 0)
        self.assertGreater(band_loss(silent, attack).item(), 0)
