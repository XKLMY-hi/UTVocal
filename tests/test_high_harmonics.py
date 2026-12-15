from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
import torch

from experiments.high_harmonics import frames, measure, fixture, summarize
from utvocal import analysis_v2 as ac
from utvocal import upper_pitch
from utvocal.dsp import SR
from utvocal.inference import open_codec
from utvocal.phrase import PhraseRenderer
from utvocal.runtime_v2 import V2Packet
from utvocal.score import Note,Score
from utvocal.v2 import EditableCodec,FORMAT,ModelConfig


class HarmonicGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def codec(self,root):
        path = root/"codec.pt"
        params = ModelConfig(width=32,depth=1,encoder_depth=1,synthesis="anchored")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(974)
            model = EditableCodec(params)
        state = dict(format=FORMAT,step=0,model=model.state_dict(),
                     provenance=dict(recipe=dict(model=asdict(params),split_high=True)))
        torch.save(state,path)
        return path

    def test_reference_calibration(self):
        a, b = 230., 291.
        x = fixture(a,1,0.)
        y = fixture(b,1,0.)
        noise = fixture(a,1,1.)
        idx = frames(ac.analyze(x))
        self.assertGreater(len(idx),40)
        table = measure(dict(x=x,y=y,noise=noise),idx,np.full(len(idx),a),np.full(len(idx),b))
        for key in ("6600","10000","16000"):
            self.assertGreater(table["x"][key]["src"],.85)
            self.assertGreater(table["y"][key]["dst"],.85)
            self.assertLess(abs(table["x"][key]["dst"]),.12)
            self.assertLess(abs(table["noise"][key]["src"]),.12)
            self.assertAlmostEqual(table["x"][key]["db"],table["noise"][key]["db"],delta=.65)

    def test_silence_and_coverage(self):
        x = np.zeros(24000,np.float32)
        self.assertEqual(len(frames(ac.analyze(x))),0)
        info = summarize([dict(source="quiet",retained=0,cases={})])["quiet"]
        self.assertEqual((info["total"],info["count"],info["bands"]),(1,0,{}))
        with self.assertRaisesRegex(ValueError,"edge"):
            measure({"raw":x},np.array([1]),np.array([120.]),np.array([170.]))

    def test_import_shift_and_packet(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self.codec(root)
            regular = open_codec(ckpt)
            codec = open_codec(ckpt,retune_upper=True)
            self.assertNotEqual(codec.cache_tag,regular.cache_tag)
            hz, target = 230.,291.
            x = fixture(hz,1,0.)
            packet = codec.encode(x)
            amount = packet.upper_periodic
            np.testing.assert_allclose(amount,upper_pitch.analyze(x,packet.frames,chunk=9),atol=1e-6)
            self.assertGreater(np.median(amount),.95)
            np.testing.assert_array_equal(packet.z,regular.encode(x).z)
            np.testing.assert_array_equal(codec.decode(packet),regular.decode(regular.encode(x)))
            packet.save(root/"high.npz")
            shifted = 1200*np.log2(target/hz)
            y = regular.decode(V2Packet.load(root/"high.npz"),shift_cents=shifted)
            np.testing.assert_array_equal(y,codec.decode(packet,shift_cents=shifted))
            idx = frames(packet.frames)
            z = measure(dict(raw=x,edited=y),idx,np.full(len(idx),hz),np.full(len(idx),target))
            for k in ("6600","10000","16000"):
                self.assertGreater(z["edited"][k]["dst"],.75)
                self.assertLess(abs(z["edited"][k]["src"]),.18)
                self.assertLess(abs(z["edited"][k]["db"]-z["raw"][k]["db"]),1.)
            for wrong in (-amount,amount[1:],amount*2,amount.astype(float),np.full_like(amount,np.nan)):
                with self.assertRaises(ValueError):
                    replace(packet,upper_periodic=wrong).validate()
            with self.assertRaises(ValueError):
                open_codec(ckpt,mode="material",retune_upper=True)

    def test_crossover_and_legacy_packet(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            codec = open_codec(self.codec(root),retune_upper=True)
            src,dst = 225.,289.
            t = np.arange(SR//2)/SR
            y = .15*np.sin(2*np.pi*src*t)
            for j in range(23,31):
                y += .008*np.sin(2*np.pi*j*src*t+j*j)
            packet = codec.encode(y)
            self.assertEqual(packet.upper_periodic.shape,(100,6))
            legacy = replace(packet,upper_periodic=packet.upper_periodic[:,1:])
            legacy.save(root/"legacy.npz")
            old = V2Packet.load(root/"legacy.npz")
            np.testing.assert_allclose(old.upper_periodic,
                upper_pitch.analyze(y,packet.frames,first=6),atol=1e-6)
            np.testing.assert_array_equal(codec.decode(packet),codec.decode(old))
            # The editor supplies absolute cents. Keep source tracking error
            # separate from the harmonic-grid synthesis check.
            shift = 1200*np.log2(dst/440)-packet.frames[:,ac.PITCH]
            result = codec.decode(packet,shift_cents=shift)
            idx = frames(packet.frames)
            out = measure(dict(raw=y,updated=result,old=codec.decode(old,shift_cents=shift)),idx,
                          np.full(len(idx),src),np.full(len(idx),dst),bands=[(5600,6400)])
            new = out["updated"]["5600"]
            self.assertGreater(new["dst"],.8)
            self.assertLess(abs(new["db"]-out["raw"]["5600"]["db"]),2.)
            with np.load(root/"legacy.npz",allow_pickle=False) as data:
                wrong = dict(data)
            wrong["pitch_version"] = upper_pitch.VERSION
            np.savez(root/"wrong.npz",**wrong)
            with self.assertRaisesRegex(ValueError,"pitch version"):
                V2Packet.load(root/"wrong.npz")

    def test_unvoiced_and_cached_ust(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self.codec(root)
            plain = open_codec(ckpt)
            codec = open_codec(ckpt,retune_upper=True)
            for x in (np.zeros(1,np.float32),np.random.default_rng(1).normal(0,.08,6173).astype("f")):
                packet = codec.encode(x)
                self.assertFalse(packet.upper_periodic.any())
                np.testing.assert_array_equal(codec.decode(packet),plain.decode(plain.encode(x)))
            bank,cache = root/"bank",root/"cache"
            bank.mkdir()
            sf.write(bank/"a.wav",fixture(230.,1,0.),SR)
            (bank/"oto.ini").write_text("a.wav=a,0,10,0,0,0\n",encoding="utf8")
            score = Score((Note("a",63,0,23981),),23981)
            PhraseRenderer(bank,plain,cache).prepare(score)
            engine = PhraseRenderer(bank,codec,cache)
            phrase = engine.prepare(score,flat=True)
            self.assertEqual(engine.cache_hits,0)
            self.assertIsNotNone(phrase.sources[0].upper)
            audio = engine.render(phrase)
            warm = PhraseRenderer(bank,codec,cache)
            np.testing.assert_array_equal(warm.render(warm.prepare(score,flat=True)),audio)
            self.assertEqual(warm.cache_hits,1)
            idx = np.arange(10,88)
            z = measure(dict(phrase=audio),idx,np.full(len(idx),230.),
                        np.full(len(idx),440*2**(-6/12)))
            self.assertGreater(z["phrase"]["6600"]["dst"],.75)


if __name__=="__main__":
    unittest.main()
