from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from utvocal import analysis_v2 as ac, bandwidth as high
from utvocal.dsp import SR
from utvocal.runtime_v2 import V2Codec, V2Packet
from utvocal.v2 import EditableCodec, FORMAT, ModelConfig


class BandwidthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = ModelConfig(width=16,depth=1,encoder_depth=1,synthesis="anchored")
        self.model = EditableCodec(self.cfg)
        t = np.arange(SR//2)/SR
        self.x = (.19*np.sin(2*np.pi*220*t)+.02*np.sin(2*np.pi*20700*t)
                  +.01*np.sin(2*np.pi*22700*t)).astype("float32")

    def test_energy_partition(self):
        s = self.model.spectrum(torch.tensor(self.x)[None])
        share = high.analyze(s)
        self.assertEqual(share.shape,(1,25))
        torch.testing.assert_close(share[:,1:-1], torch.full((1,23),.2), atol=2e-4, rtol=0)
        p = torch.tensor(ac.analyze(self.x))[None]
        mag = s.clone()
        mag[..., high.START:high.SPLIT] *= .3
        mag[..., high.SPLIT:] *= .04
        out = high.restore(self.model,mag,p,share)
        torch.testing.assert_close(out[...,:high.START],mag[...,:high.START],atol=0,rtol=0)
        expected = high.power(s)
        result = high.power(self.model.spectrum(self.model.synthesize(out)))
        for a,b in zip(result,expected):
            torch.testing.assert_close(a[:,2:-2],b[:,2:-2],rtol=.01,atol=1e-7)
        with self.assertRaises(ValueError):
            high.analyze(s[:,:-1])
        with self.assertRaises(ValueError):
            high.restore(self.model,s,p,share[:,:-1])

    def test_crop_edges_and_different_bandwidths_in_one_batch(self):
        t = np.arange(len(self.x))/SR
        narrow = (.3*np.cos(2*np.pi*1200*t)+.01*np.cos(2*np.pi*20980*t)).astype("float32")
        waves = torch.tensor(np.stack([self.x,narrow,np.zeros_like(self.x)]))
        spec = self.model.spectrum(waves)
        # The cropped cosine excites top bins at either end despite an empty stopband.
        self.assertGreater(float(spec[1,0,high.SPLIT:].abs().max()),1e-5)
        share = high.analyze(spec)
        self.assertTrue(torch.equal(share[1:],torch.zeros_like(share[1:])))
        self.assertGreater(float(share[0,3:-3].mean()),.19)

    def test_packet_versions_modes_and_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"codec.pt"
            torch.save(dict(format=FORMAT,model=self.model.state_dict(),step=0,
                            provenance=dict(recipe=dict(model=asdict(self.cfg),split_high=True))),path)
            for mode in ("auto","mixed","material"):
                saved = Path(tmp)/(mode+".npz")
                codec = V2Codec(path,mode=mode)
                legacy = V2Codec(path,mode=mode,split_high=False)
                self.assertNotEqual(legacy.cache_tag,codec.cache_tag)
                packet = codec.encode(self.x[:-89])
                self.assertIsNone(legacy.encode(self.x).upper_share)
                packet.save(saved)
                restored = V2Packet.load(saved)
                np.testing.assert_array_equal(packet.upper_share,restored.upper_share)
                np.testing.assert_array_equal(legacy.decode(restored),codec.decode(packet))
                np.testing.assert_array_equal(codec.decode(codec.encode(np.zeros(77))),np.zeros(77))
                for x in (packet.upper_share[:-1],np.ones(25),np.full(25,-.01,np.float32),
                          np.full(25,1.01,np.float32),np.full(25,np.nan,np.float32)):
                    with self.assertRaises(ValueError):
                        replace(packet,upper_share=x).validate()
            with np.load(saved,allow_pickle=False) as source:
                bad = dict(source)
            bad["upper_version"] = "later"
            invalid = Path(tmp)/"incompatible.npz"
            np.savez(invalid,**bad)
            with self.assertRaises(ValueError):
                V2Packet.load(invalid)


if __name__ == "__main__":
    unittest.main()
