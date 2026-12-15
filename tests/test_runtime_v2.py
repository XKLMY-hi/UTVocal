import dataclasses
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from experiments.check_pitch import track
from utvocal.dsp import SR
from utvocal.inference import open_codec
from utvocal.phrase import PhraseRenderer
from utvocal.runtime_v2 import V2Codec, V2Packet
from utvocal.score import Note, Score
from utvocal.v2 import EditableCodec, FORMAT, ModelConfig


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        torch.set_num_threads(2)
        cfg = ModelConfig(width=32, depth=1, encoder_depth=1)
        path = self.root/"v2.pt"
        torch.manual_seed(231)
        torch.save(dict(format=FORMAT, step=0, model=EditableCodec(cfg).state_dict(),
                        provenance=dict(recipe=dict(model=dataclasses.asdict(cfg)))), path)
        self.codec = open_codec(path)
        self.path = path
        self.samples = (.25*np.sin(2*np.pi*215*np.arange(SR//2-57)/SR)).astype("float32")

    def test_v2_packet(self):
        self.assertIsInstance(self.codec, V2Codec)
        packet = self.codec.encode(self.samples)
        path = self.root/"example.npz"
        packet.save(path)
        original = self.codec.decode(packet)
        self.assertEqual(original.shape, self.samples.shape)
        np.testing.assert_array_equal(self.codec.decode(V2Packet.load(path)), original)
        shifted = self.codec.decode(packet, shift_cents=1200.)
        self.assertLess(abs(np.nanmedian(track(shifted))-430), .5)
        np.testing.assert_allclose(self.codec.decode(packet, gain_db=-6.),
                                   original*(10**(-.3)), atol=2e-6)
        with self.assertRaises(ValueError):
            self.codec.decode(dataclasses.replace(packet, checkpoint="invalid"))
        with self.assertRaises(ValueError):
            self.codec.decode(dataclasses.replace(packet, z=packet.z[:-1]))
        with self.assertRaises(ValueError):
            open_codec(self.path, pitch_head=self.path)

    def test_nonperiodic_mode_and_silence(self):
        other = open_codec(self.path, mode="material")
        packet = other.encode(self.samples)
        with self.assertRaises(ValueError):
            self.codec.decode(packet, shift_cents=300.)
        self.assertFalse(packet.frames[:, -1].any())
        silent = self.codec.encode(np.zeros_like(self.samples))
        self.assertFalse(self.codec.decode(silent).any())

    def test_render_edit_and_cache(self):
        bank = self.root/"test"
        bank.mkdir()
        cache = self.root/"cache"
        sf.write(bank/"a.wav", self.samples, SR)
        (bank/"oto.ini").write_text("a.wav=あ,0,35,0,20,4\n", encoding="utf8")
        score = Score((Note("あ", 69, 0, 17009), Note("あ", 68, 22000, 47884)), 49157)
        engine = PhraseRenderer(bank, self.codec, cache)
        phrase = engine.prepare(score, flat=True)
        audio = engine.render(phrase)
        edit = engine.render(phrase, phrase.pitch+100)
        self.assertEqual(len(audio), score.samples+phrase.lead)
        self.assertEqual(np.max(np.abs(audio[19000:20800])), 0.)
        self.assertLess(abs(np.nanmedian(track(audio[1800:16000]))-440), .5)
        self.assertLess(abs(np.nanmedian(track(edit[1800:16000]))-466.16), .5)
        warm = PhraseRenderer(bank, self.codec, cache)
        np.testing.assert_array_equal(audio, warm.render(warm.prepare(score, flat=True)))
        self.assertEqual(warm.cache_hits, 1)
        other = PhraseRenderer(bank, open_codec(self.path, mode="material"), cache)
        other.prepare(score)
        self.assertEqual(other.cache_hits, 0)
