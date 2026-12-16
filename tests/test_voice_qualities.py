import unittest

import numpy as np

from experiments import extreme_paired as pairs, tpu_audit, voice_qualities as vq
from utvocal.dsp import SR


def tone(hz, n=vq.CLIP, sample_rate=SR):
    t = np.arange(n)*2*np.pi*hz/sample_rate
    return np.asarray(.4*np.sin(t)+.2*np.sin(2*t), np.float32)


class VoiceQualityTests(unittest.TestCase):
    def test_energy_selection_is_scale_invariant(self):
        x = tone(235., 48000, 44100)
        y = vq.excerpt(x, 44100)
        self.assertEqual(len(y), vq.CLIP)
        self.assertAlmostEqual(float(abs(y).max()), .5, places=5)
        np.testing.assert_allclose(vq.excerpt(x*.5, 44100), y, atol=5.e-6)
        for x in (np.zeros(SR), tone(180., 100), np.full(SR, np.nan), np.ones((2, SR))):
            with self.assertRaises(ValueError):
                vq.excerpt(x, SR)

    def test_harmonics_and_noise(self):
        p = vq.analyze(tone(220.))
        self.assertAlmostEqual(p.pitch, -1200., delta=.5)
        self.assertAlmostEqual(p.values["h1h2_db"], 20*np.log10(2.), delta=.05)
        noise = vq.analyze(np.random.default_rng(31).normal(0., .1, vq.CLIP).astype(np.float32))
        self.assertIsNone(noise.pitch)
        self.assertNotIn("h1h2_db", noise.values)
        self.assertLess(noise.values["periodicity"], p.values["periodicity"])
        self.assertGreater(noise.values["flatness_db"], p.values["flatness_db"])
        self.assertEqual(vq.summary([p, noise])["stable"], 1)
        pairs0 = [("a", p, noise), ("b", p, p), ("c", p, vq.analyze(tone(246.94)))]
        stats = vq.contrast(pairs0)
        self.assertEqual([stats[k]["n"] for k in ("all", "stable", "matched")], [3, 2, 1])
        self.assertNotIn("h1h2_db", stats["all"]["effects"])
        self.assertEqual(stats["matched"]["effects"]["h1h2_db"]["median"], 0.)

    def test_strict_comparison_requires_two_marked_conditions(self):
        t = vq.analyze(tone(200.))
        grouped = {"ModalV":{(j, "a"): (j != 2, t) for j in range(3)},
                   "TenseV":{(j, "a"): (j != 0, t) for j in range(3)}}
        self.assertEqual(tpu_audit.panel(grouped)["TenseV"]["recordings"]["n"], 1)
        self.assertEqual(tpu_audit.panel(grouped, strict=False)["TenseV"]["recordings"]["n"], 3)
        proxy = tpu_audit.pressure_proxy(grouped, "TenseV", -5.)
        self.assertEqual(proxy["performers"], 1)
        self.assertEqual(proxy["fixed_mae"], 5.)

    def test_extreme_pair_inventory_excludes_rank_zero_and_lyrics(self):
        def row(name, rank, suffix="", v="u"):
            return dict(name=name, type="Technique", range="Mid", vowel=v, authors_rank=str(rank),
                        singer_id="7", file_name=f"Singer7_{name}_Mid_{v}{suffix}.wav")
        clear, harsh = pairs.MODES
        fixtures = [row(clear, 2), row(harsh, 0), row(harsh, 2, v="lyrics")]
        self.assertEqual(pairs.choose(fixtures), [])
        fixtures.extend([row(harsh, 1, "_b"), row(harsh, 2, "_c")])
        chosen = pairs.choose(fixtures)
        self.assertEqual(chosen, pairs.choose(fixtures[::-1]))
        self.assertEqual(chosen[0][1][1], "Singer7_DeathGrowl_Mid_u_c.wav")
        self.assertEqual(pairs.partition(5), "test")
        self.assertEqual(pairs.partition(11), "valid")
        self.assertEqual(pairs.partition(7), "train")
        with self.assertRaises(ValueError):
            pairs.partition(0)
