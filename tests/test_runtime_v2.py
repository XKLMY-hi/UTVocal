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
from utvocal import analysis_v2 as ac, mixed, resampling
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

    def test_checkpoint_selects_pitch_detector(self):
        state = torch.load(self.path,map_location="cpu",weights_only=True)
        t = np.arange(SR//2)/SR
        phase = 2*np.pi*225*t
        x = .15*np.sin(phase)+sum(.008*np.sin(phase*j+j*j) for j in range(23,31))
        self.assertEqual(self.codec.analysis,ac.VERSION)
        old = self.codec.encode(x)
        state["provenance"]["recipe"]["analysis"] = ac.REFINED
        path = self.root/"updated.pt"
        torch.save(state,path)
        updated = open_codec(path)
        self.assertNotEqual(self.codec.cache_tag,updated.cache_tag)
        packet = updated.encode(x)
        self.assertEqual(updated.analysis,ac.REFINED)
        np.testing.assert_array_equal(packet.frames,ac.analyze(x,version=ac.REFINED))
        self.assertGreater(float(np.median(old.frames[:,ac.PITCH]-packet.frames[:,ac.PITCH])),50)
        # This fixture also fools the legacy *measurement* autocorrelation
        # (233 Hz on the 225 Hz input). The known strongest component is H1.
        def dominant(wave):
            return np.argmax(abs(np.fft.rfft(wave*np.hanning(len(wave)),n=4*SR)))/4.
        self.assertEqual(dominant(x),225.)
        self.assertGreater(abs(dominant(self.codec.decode(old))-225.),7.)
        for cents in (0.,-100.,100.):
            y = updated.decode(packet,shift_cents=cents)
            self.assertAlmostEqual(dominant(y),225*2**(cents/1200),delta=.3)
        with self.assertRaises(ValueError):
            updated.decode(old)
        state["provenance"]["recipe"]["analysis"] = "unknown"
        torch.save(state,path)
        with self.assertRaisesRegex(ValueError,"version"):
            open_codec(path)

    def test_nonperiodic_mode_and_silence(self):
        other = open_codec(self.path, mode="material")
        packet = other.encode(self.samples)
        with self.assertRaises(ValueError):
            self.codec.decode(packet, shift_cents=300.)
        self.assertFalse(packet.frames[:, -1].any())
        silent = self.codec.encode(np.zeros_like(self.samples))
        self.assertFalse(self.codec.decode(silent).any())

    def test_anchored_phase_and_tokens(self):
        for tokens in (1, 2, 4):
            cfg = ModelConfig(width=32, depth=1, encoder_depth=1, synthesis="anchored",
                              tokens_per_block=tokens)
            model = EditableCodec(cfg)
            ckpt = self.root/f"anchors-{tokens}.pt"
            torch.save(dict(format=FORMAT, step=0, model=model.state_dict(),
                            provenance=dict(recipe=dict(model=dataclasses.asdict(cfg)),
                                            resampler=resampling.VERSION)), ckpt)
            codec = open_codec(ckpt)
            packet = codec.encode(self.samples)
            self.assertEqual(packet.angles.shape, (25, 16))
            self.assertEqual(packet.z.shape, (25, 32))
            path = self.root/f"a-{tokens}.npz"
            packet.save(path)
            y = codec.decode(packet)
            np.testing.assert_array_equal(codec.decode(V2Packet.load(path)), y)
            self.assertLess(np.mean((self.samples[2400:-2400]-y[2400:-2400])**2), 1e-4)
            shifted = codec.decode(packet, shift_cents=700.)
            self.assertLess(abs(np.nanmedian(track(shifted))-215*2**(7/12)), 1.)
            with self.assertRaises(ValueError):
                codec.decode(dataclasses.replace(packet, angles=None))
            with self.assertRaises(ValueError):
                dataclasses.replace(packet, angles=np.full_like(packet.angles, np.nan)).validate()
            material = open_codec(ckpt, mode="material")
            noise = material.encode(self.samples)
            self.assertIsNone(noise.angles)
            self.assertTrue(np.isfinite(material.decode(noise)).all())
            silent = codec.encode(np.zeros(49, np.float32))
            np.testing.assert_array_equal(codec.decode(silent), np.zeros(49))
            bank = self.root/f"bank-{tokens}"
            bank.mkdir()
            sf.write(bank/"v.wav", self.samples, SR)
            (bank/"oto.ini").write_text("v.wav=あ,0,32,0,12,2\n", encoding="utf8")
            renderer = PhraseRenderer(bank, codec)
            phrase = renderer.prepare(Score((Note("あ", 69, 0, 38400),), 38400), flat=True)
            self.assertLess(abs(np.nanmedian(track(renderer.render(phrase)))-440), .5)
        for options in (dict(tokens_per_block=3), dict(tokens_per_block=2, latent=31),
                        dict(synthesis="unknown")):
            with self.assertRaises(ValueError):
                ModelConfig(**options)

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
        noisy = PhraseRenderer(bank, open_codec(self.path, mode="mixed"), cache)
        prepared = noisy.prepare(score, flat=True)
        self.assertEqual(noisy.cache_hits, 0)
        self.assertEqual(len(noisy.render(prepared)), score.samples+phrase.lead)
        fresh = PhraseRenderer(bank, open_codec(self.path, mode="mixed"), cache)
        np.testing.assert_array_equal(noisy.render(prepared), fresh.render(fresh.prepare(score, flat=True)))
        self.assertEqual(fresh.cache_hits, 1)

    def test_mixed_is_offline_chunk_invariant_and_conserves_power(self):
        from experiments.mixed_support import render
        codec = open_codec(self.path, mode="mixed")
        wave = self.samples+np.random.default_rng(4733).normal(0,.13,len(self.samples)).astype("float32")
        packet = codec.encode(wave)
        raw = self.codec.encode(wave)
        # Both render paths keep the diffuse noise independent of the pitch edit.
        self.assertGreater(packet.frames[:,ac.STRENGTH].mean(), raw.frames[:,ac.STRENGTH].mean()+.1)
        self.assertTrue((packet.floor > 0).any())
        t = np.pad(wave, (0,len(packet.frames)*240-len(wave)))
        p, f = mixed.analyze(t, raw.frames, chunk=13)
        np.testing.assert_allclose(p, packet.frames, atol=1e-5)
        np.testing.assert_allclose(f, packet.floor, atol=1e-7)
        tone, _, _ = codec.prepare(packet)
        recovered = torch.exp(tone[0,:,mixed.BANDS]*10).numpy()+packet.floor
        np.testing.assert_allclose(recovered, np.exp(p[:,mixed.BANDS]*10), atol=1e-7, rtol=2e-6)
        path = self.root/"mixed.npz"
        packet.save(path)
        y = self.codec.decode(V2Packet.load(path))
        np.testing.assert_array_equal(y, codec.decode(packet))
        np.testing.assert_allclose(y, render(self.codec, wave, None, refined=True)["mix"], atol=1e-6)
        self.assertFalse(np.array_equal(y, codec.decode(packet, seed=31)))
        for value in (None, -f, f[:1], np.full_like(f,np.nan), np.ones_like(f)):
            with self.assertRaises(ValueError):
                dataclasses.replace(packet, floor=value).validate()
        with self.assertRaises(ValueError):
            dataclasses.replace(packet, mode="material").validate()
        for x in (np.zeros(19,"float32"), np.zeros(SR//5,"float32"),
                  np.random.default_rng(156).normal(0,.05,SR//2).astype("float32")):
            a = codec.encode(x)
            self.assertFalse(a.floor.any())
            self.assertFalse(a.frames[:,ac.ACTIVE].any())
            np.testing.assert_array_equal(codec.decode(a), self.codec.decode(self.codec.encode(x)))
