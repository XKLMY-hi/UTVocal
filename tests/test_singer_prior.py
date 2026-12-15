from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments import singer_data as ds, reference_cases as cases, train_singer as train
from experiments.singer_crossfit import fold_sets
from utvocal import analysis_v2 as ac, singer_prior as sp


def mock_panel(split):
    names = tuple(sorted(ds.allowed(split)))
    counts = np.zeros((len(names), 2, len(ds.MODES), len(ds.ANCHORS), 5), int)
    counts[..., 6:10, :] = 1
    rng = np.random.default_rng(201)
    singer = rng.normal(0., .09, (len(names), 1, 1, 1, 1, ds.WIDTH))
    pattern = rng.normal(0., .10, (1, 1, 1, 1, 5, ds.WIDTH))
    voice = singer+pattern+rng.normal(0., .05, (*counts.shape, ds.WIDTH))
    voice[..., :sp.N] -= voice[..., :sp.N].mean(-1, keepdims=True)
    return ds.Panel(names, voice*counts[..., None], counts, np.broadcast_to(np.array(ds.ANCHORS)[:, None],
                                                                        counts.shape))


class SingerStudyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.train = mock_panel("train")
        self.dev = mock_panel("valid")
        self.support, self.pop = cases.means(self.train)
        self.design = cases.Design(self.train, self.support, self.pop)
        self.gain = cases.fit_gains(self.design)

    def test_strict_partitions_and_crossed_sources(self):
        with self.assertRaises(ValueError):
            cases.means(self.dev)
        mixed = replace(self.train, names=self.dev.names+self.train.names[2:])
        with self.assertRaises(ValueError):
            cases.means(mixed)
        tasks = self.design.episodes
        self.assertTrue(np.all(tasks[:, 2] != tasks[:, 4]))
        self.assertTrue(np.all(tasks[:, 2] != tasks[:, 5]))
        self.assertTrue(np.all(tasks[:, 4] != tasks[:, 5]))
        used = []
        for enrolled, held in fold_sets(self.train):
            self.assertFalse(set(enrolled.names).intersection(held.names))
            used.extend(held.names)
        self.assertCountEqual(used, self.train.names)
        with self.assertRaises(ValueError):
            list(fold_sets(self.dev))

    def test_pitch_windows_and_relative_band_invariance(self):
        p = np.zeros((64, ac.CHANNELS), dtype=np.float32)
        p[:, ac.STRENGTH] = 1.
        p[:, ac.PITCH] = -600.
        p[:, ac.LEVEL] = -.6
        p[:, ac.BANDS] = -.9
        self.assertEqual(list(ds.select(p)), [(63, 0, 63.)])
        orig = ds.summary(p[:ds.WINDOW])
        p[:, ac.LEVEL] += .16
        p[:, ac.BANDS] += .16
        np.testing.assert_allclose(orig, ds.summary(p[:ds.WINDOW]), atol=1.e-6)
        p[::8, ac.PITCH] += 150.
        self.assertEqual(list(ds.select(p)), [])
        p[:, ac.PITCH] = -450.
        self.assertEqual(list(ds.select(p)), [])

    def test_mask_moments_equal_exhaustive_enumeration(self):
        rng = np.random.default_rng(221)
        x = rng.normal(size=(5, 5, 32))
        for count in range(1, 6):
            for seen in [False, True]:
                if count == 5 and not seen:
                    continue
                estimate, _, variance = cases.moments(x, np.arange(5), count, int(seen))
                for v in range(5):
                    observed = np.array([x[v, list(indices)].mean(0)
                                         for indices in combinations(range(5), count) if (v in indices) == seen])
                    np.testing.assert_allclose(observed.mean(0), estimate[v], atol=1.e-12)
                    self.assertAlmostEqual(observed.var(0).sum(), variance[v])
            for m in cases.masks(count):
                np.testing.assert_array_equal(m.sum(1), count)
                np.testing.assert_array_equal(np.diag(m), count == 5)

    def test_hidden_rows_cannot_change_any_prediction(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(702)
            model = sp.SetModel(24).eval()
        index = np.array([0, 5, 7, 11])
        tasks = self.design.episodes[index]
        valid = ~cases.FIVE[tasks[:, 3]]
        before = cases.predict(self.design, self.gain, model, tasks, valid)
        s, m, t, v, z, _ = tasks.T
        self.design.real[s, m, t, v] = 50.
        # Corrupt only the hidden observation in one task per check.
        for i in range(len(index)):
            cached = self.design.x[s[i], z[i], v[i]].copy()
            self.design.x[s[i], z[i], v[i]] = 5000.
            after = cases.predict(self.design, self.gain, model, tasks[i:i+1], valid[i:i+1])
            for method in before:
                np.testing.assert_allclose(before[method][i], after[method][0], atol=1.e-6)
            self.design.x[s[i], z[i], v[i]] = cached

    def test_signature_order_and_training_runtime_parity(self):
        with torch.random.fork_rng(devices=[]):
            model = sp.SetModel(16).eval()
        prior = sp.SingerPrior(self.support, self.pop, self.gain, model)
        s, m, t, v, z, _ = row = self.design.episodes[0]
        refs = [SimpleNamespace(vowel=sp.VOWELS[k], midi=ds.ANCHORS[z], source=str(k),
                                envelope=self.train.support[s, z, k, :sp.N]) for k in range(5) if k != v]
        sig = prior.prepare(refs)
        np.testing.assert_array_equal(sig.deviation, prior.prepare(reversed(refs)).deviation)
        self.assertFalse(sig.deviation[v].any())
        expected = cases.predict(self.design, self.gain, model, row[None], sig.present[None])
        for name in ("learned", "scalar"):
            env = prior.predict(sig, sp.VOWELS[v], ds.ANCHORS[t], sp.MODES[m], neural=name == "learned")
            np.testing.assert_allclose(env-env.mean(), expected[name][0], atol=1.e-6)
        with self.assertRaises(ValueError):
            prior.prepare(refs+refs[:1])
        with self.assertRaises(ValueError):
            prior.prepare([])
        with self.assertRaises(ValueError):
            prior.predict(sig, "a", np.inf)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"singer.pt"
            torch.save(dict(format=sp.FORMAT, config={"width":16}, network=model.state_dict(),
                            support=torch.tensor(self.support), population=torch.tensor(self.pop),
                            gains=torch.tensor(self.gain), proof={"seed":15}), path)
            stored, proof = sp.SingerPrior.load(path)
            self.assertEqual(proof, {"seed":15})
            np.testing.assert_array_equal(stored.predict(sig, "o", 60.), prior.predict(sig, "o", 60.))

    def test_reproducible_masking_and_gradients(self):
        batch = cases.Sampler(self.design, self.gain, 993).draw(96)
        for x, y in zip(batch, cases.Sampler(self.design, self.gain, 993).draw(96)):
            self.assertTrue(torch.equal(x, y))
        x, mask, v, _, _, _, _ = batch
        self.assertTrue(torch.equal(mask[:96], mask[96:]))
        self.assertFalse(torch.any(x[~mask]))
        self.assertTrue((~mask[torch.arange(len(x)), v]).any())
        model = sp.SetModel(16)
        loss, _, _ = train.objective(model, batch, .25)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        model.eval()
        zeros = model(torch.zeros_like(x), *batch[1:5])
        torch.testing.assert_close(zeros, torch.zeros_like(zeros))
        y = np.arange(9.)[:, None].repeat(32, axis=1)
        self.assertAlmostEqual(cases.spread(y, [0, 3, 6]), np.std([0., 1., 2.])*cases.DB)

    def test_local_filter_is_odd_and_hides_unseen_observations(self):
        batch = cases.Sampler(self.design, self.gain, 114).draw(16)
        x, mask, v, midi, mode = batch[:5]
        model = sp.network(12, "filter").eval()
        y = model(x, mask, v, midi, mode)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 184)
        torch.testing.assert_close(y, -model(-x, mask, v, midi, mode))
        contaminated = x.masked_fill(~mask[..., None], float("nan"))
        torch.testing.assert_close(y, model(contaminated, mask, v, midi, mode))
        torch.testing.assert_close(y.mean(1), torch.zeros(len(x)))
        self.assertTrue(torch.any(y))
        train.objective(model, batch, .0)[0].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):
            sp.network(8, "unrecognized")

    def test_warp_keeps_paired_sources_and_target_aligned(self):
        rows = self.design.episodes[[2, 5, 8, 13]]
        s, m, t, v, z, other = rows.T
        random = np.random.default_rng(3232)
        factors = np.exp2(random.uniform(-.22, .22, len(s)))
        x, truth = cases.augmented(self.design, rows, np.random.default_rng(3232), .22)
        for j, factor in enumerate(factors):
            def warp(curve):
                y = sp.bound(np.interp(np.array(ac.KNOTS)/factor, ac.KNOTS, curve))
                return y-y.mean()

            for group, index in enumerate((z[j], other[j])):
                ref = self.train.support[s[j], index, :, :sp.N]
                expected = np.stack([warp(r) for r in ref])
                actual = x[j+group*len(s)]*sp.SIGMA+self.support[index]
                np.testing.assert_allclose(actual, expected, atol=1.e-6)
            real = self.design.real[s[j], m[j], t[j], v[j]]
            output = truth[j]*sp.SIGMA+self.pop[m[j], t[j], v[j]]
            np.testing.assert_allclose(output, warp(real), atol=1.e-6)

    def test_filter_fit_checkpoint_and_holdout(self):
        state, history = train.train(self.train, self.dev, 12, steps=2, batch=6, interval=2,
                                     seed=321, consistency=0., encoder="filter", stretch=.22)
        self.assertEqual(history["step"], 2)
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"singer.pt"
            torch.save(dict(state, proof={"seed":321}), file)
            prior, proof = sp.SingerPrior.load(file)
        self.assertEqual(proof["seed"], 321)
        self.assertIsInstance(prior.model, sp.FrequencyFilter)
        design = cases.Design(self.dev, prior.support, prior.population)
        metrics = cases.evaluate(design, prior.gains, prior.model, gallery=self.train)
        score = train.selection(metrics["4"]["macro"]["learned"])
        self.assertAlmostEqual(history["history"][0]["selection"], score, places=5)

    def test_balance_adjusts_training_grid_only(self):
        a, b = cases.means(self.train, "source")
        self.assertEqual(a.shape, self.support.shape)
        self.assertGreater(float(abs(a-self.support).max()), 1.e-4)
        np.testing.assert_array_equal(b, self.pop)
        a2, b2 = cases.means(self.train, "both")
        np.testing.assert_array_equal(a, a2)
        self.assertGreater(float(abs(b2-self.pop).max()), 1.e-4)
        with self.assertRaises(ValueError):
            cases.means(self.dev, "source")
        with self.assertRaises(ValueError):
            cases.means(self.train, "undefined")
        shifted = self.train.values.copy()
        shifted[self.train.count == 0] = 80.
        a3, b3 = cases.means(replace(self.train, values=shifted), "both")
        np.testing.assert_array_equal(a2, a3)
        np.testing.assert_array_equal(b2, b3)

    def test_multipitch_profile_weights_vowels_equally(self):
        prior = sp.SingerPrior(self.support, self.pop, self.gain)
        items = [SimpleNamespace(vowel=sp.VOWELS[k], midi=ds.ANCHORS[z], source=f"{k}-{z}",
                                 envelope=self.train.support[0, z, k, :sp.N])
                 for k, z in [(0, 6), (1, 6), (0, 8), (0, 9)]]
        sig = prior.prepare(items)
        individual = [prior.prepare([r]).deviation for r in items]
        np.testing.assert_array_equal(sig.present, [True, True, False, False, False])
        np.testing.assert_allclose(sig.deviation[0], np.mean(individual, axis=0)[0]*4/3)
        np.testing.assert_array_equal(sig.deviation[1], individual[1][1])
        np.testing.assert_array_equal(sig.deviation, prior.prepare(items[::-1]).deviation)
