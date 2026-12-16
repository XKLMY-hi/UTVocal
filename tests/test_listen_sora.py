import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from experiments import score_isolation as iso, listen_sora as demo
from utvocal import score


class ListeningTests(unittest.TestCase):
    def setUp(self):
        self.x = (.45*np.sin(2*np.pi*np.arange(demo.SAMPLES)/120)).astype(np.float32)
        self.y = 1.5*self.x[::-1]
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def test_compare_and_one_bit(self):
        a, b = self.x, self.x.copy()
        self.assertEqual(iso.compare(a,b)["different"],0)
        b[0] = -0.
        b[-3] = np.nextafter(a[-3],np.float32(1))
        stats = iso.compare(a,b)
        self.assertEqual((stats["different"],stats["first"],stats["last"]),(2,0,len(a)-3))
        self.assertGreater(stats["max_delta"],0.)
        for invalid in (a[:-1],a.astype(np.float64),a*0,a*3,a*np.nan):
            with self.assertRaises(ValueError):
                iso.compare(a,invalid)

    def test_levels_export_and_medley(self):
        before = self.x.copy()
        impulse = np.zeros_like(self.y)
        impulse[100] = .9
        z,gains = demo.levels((self.x,self.y,impulse))
        np.testing.assert_array_equal(self.x,before)
        np.testing.assert_allclose(z[0],self.x*10**(gains[0]/20.),atol=1.e-7)
        self.assertAlmostEqual(abs(z).max(),10**(-1./20.))
        self.assertLess(np.std(np.mean(z*z,axis=1)),1.e-10)
        mix = demo.medley(list(z))
        self.assertEqual(len(mix),round(16.2*demo.SR))
        self.assertEqual(abs(mix[demo.SAMPLES:268800]).max(),0)
        np.testing.assert_array_equal(mix[268800:268800+demo.SAMPLES],z[1])
        f = self.root/"mix.wav"
        demo.wave(f,mix)
        self.assertEqual(sf.info(f).subtype,"PCM_16")
        with self.assertRaises(FileExistsError):
            demo.wave(f,mix)
        with self.assertRaises(ValueError):
            iso.read(f)
        for invalid in (self.x*0,self.x*np.nan,self.x[1:]):
            with self.assertRaises(ValueError):
                demo.levels((self.x,invalid))

    def test_player(self):
        song = score.read_ust(iso.ROOT/iso.FILES["score"])
        pitch = {"cents_from_A4":[-900]*1000}
        signals = dict(auto=self.x,expression=self.y,flat=self.x*.5,vowels=self.y*.75)
        path = self.root/"demo.html"
        demo.player(path,song,pitch,signals)
        page = path.read_text("utf8")
        payload = json.loads(page.split('id="payload" type="application/json">')[1].split("</script>")[0])
        self.assertEqual([s["id"] for s in payload["tracks"]],list(signals))
        self.assertEqual(payload["reference"],demo.REFERENCE)
        self.assertNotIn("__SORA_DATA__",page)
        self.assertIn("default-src 'none'",page)
        self.assertNotIn("fetch(",page)
        for track,ref in zip(payload["tracks"],demo.levels(list(signals.values()))[0]):
            x = np.frombuffer(base64.b64decode(track["pcm"]),dtype="<i2")/32768.
            np.testing.assert_allclose(x,ref,rtol=0,atol=.5/32768.)
        signals["units"] = self.x
        with self.assertRaises(ValueError):
            demo.player(self.root/"incomplete.html",song,pitch,signals)

    def test_svs_player_uses_private_local_pcm_and_the_correct_pitch_per_condition(self):
        from experiments import svs_listen as svs
        sheet = score.read_ust(iso.ROOT/iso.FILES["score"])
        items = svs.NEURAL|svs.CLASSIC
        tracks = {k:(self.x/(i+1),np.full(1000,i-600.)) for i,k in enumerate(items)}
        path = self.root/"svs.html"
        svs.player(path,sheet,tracks)
        page = path.read_text("utf8")
        data = json.loads(page.split('id="payload" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(data["encoding"],"f32le")
        self.assertEqual(len(data["pairs"]),len(svs.PAIRS))
        self.assertNotIn("fetch(",page)
        self.assertNotIn(str(self.root),page)
        for row in data["tracks"]:
            audio,pitch = tracks[row["id"]]
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(row["pcm"]),"<f4"),audio)
            np.testing.assert_array_equal(row["pitch"],pitch)
        for (_,i,j),(_,left,right) in zip(data["pairs"],svs.PAIRS,strict=True):
            self.assertEqual((data["tracks"][i]["id"],data["tracks"][j]["id"]),(left,right))
        for bad in (dict(tracks,auto=(self.x[:-1],pitch)),dict(tracks,auto=(self.x,pitch*np.nan)),
                    dict(tracks,original=(self.x,pitch)),{k:v for k,v in tracks.items() if k!="utau-shared"}):
            with self.assertRaises(ValueError):
                svs.player(self.root/"bad.html",sheet,bad)
        self.assertFalse((self.root/"bad.html").exists())
