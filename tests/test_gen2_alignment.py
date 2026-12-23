import itertools
import unittest
import numpy as np
from scipy.special import logsumexp

from utvocal.gen2.alignment import Boundary, align


class AlignmentTests(unittest.TestCase):
    def test_matches_exhaustive_paths_and_marginals(self):
        rng = np.random.default_rng(403)
        for trial in range(12):
            with self.subTest(trial=trial):
                n = 9
                x = rng.normal(size=(n, 3))
                labels = [0, 1, 0, 2]
                positions = [[0, 2, 3, 5], [2, 3, 4, 5, 6], [4, 5, 6, 7, 8]]
                windows = [
                    Boundary(np.array(p), rng.normal(size=len(p))) for p in positions
                ]
                duration = rng.uniform(0.5, 3, (4, 2))
                lower = [trial % 2, 1, 0, 2]
                options = {}
                for seq in itertools.product(*(range(len(p)) for p in positions)):
                    cuts = [0] + [p[j] for p, j in zip(positions, seq)] + [n]
                    score = sum(b.scores[j] for b, j in zip(windows, seq))
                    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                        if hi - lo < lower[i]:
                            break
                        mean, sigma = duration[i]
                        score += (
                            x[lo:hi, labels[i]].sum()
                            - 0.5 * ((hi - lo - mean) / sigma) ** 2
                        )
                    else:
                        options[tuple(cuts)] = score
                result = align(x, labels, windows, duration=duration, minimum=lower)
                best = max(options, key=options.get)
                log_z = logsumexp(list(options.values()))
                np.testing.assert_array_equal(result.cuts, best)
                self.assertAlmostEqual(result.score, options[best])
                self.assertAlmostEqual(result.log_partition, log_z)
                for i, (grid, mass) in enumerate(zip(positions, result.posterior)):
                    expected = [
                        sum(
                            np.exp(v - log_z)
                            for path, v in options.items()
                            if path[i + 1] == t
                        )
                        for t in grid
                    ]
                    np.testing.assert_allclose(
                        mass, expected, rtol=1.0e-11, atol=1.0e-12
                    )

    def test_frame_offsets_and_equal_candidates(self):
        b = Boundary([1, 2, 3], [0, 0, 0])
        result = align(np.full((4, 2), -1e5), [0, 1], [b])
        self.assertAlmostEqual(result.score, -4.0e5)
        self.assertAlmostEqual(result.log_partition, -4.0e5 + np.log(3))
        np.testing.assert_allclose(result.posterior[0], np.full(3, 1 / 3))
        np.testing.assert_array_equal(result.cuts, [0, 1, 4])

    def test_single_segment(self):
        result = align([[0, 1], [0, 3]], [1], [], duration=[[3, 2]])
        self.assertEqual(result.posterior, ())
        self.assertEqual(result.score, 4 - 0.125)
        self.assertEqual(result.log_partition, result.score)

    def test_rejects_bad_shapes_and_unreachable_grids(self):
        x = np.ones((4, 2))
        for bad in (
            Boundary([2, 1], [0, 0]),
            Boundary([], []),
            Boundary([0], [0]),
            Boundary(np.array([2, 1], dtype=np.uint16), [0, 0]),
            Boundary([4], [0]),
            Boundary([1.1], [0]),
            Boundary([2, 2], [0, 0]),
            Boundary([2], [np.nan]),
            Boundary([1], [1, 2]),
        ):
            with self.assertRaises(ValueError):
                align(x, [0, 1], [bad])
        for kwargs in (
            dict(minimum=[-1]),
            dict(minimum=[2, 2]),
            dict(duration=[[1, 0]]),
            dict(duration=[[2, np.inf]]),
        ):
            with self.assertRaises(ValueError):
                align(x, [0], [], **kwargs)
        with self.assertRaises(ValueError):
            align(x, [0, 3], [Boundary([1], [0])])
        with self.assertRaises(ValueError):
            align(x, [0, 1, 0], [Boundary([3], [0]), Boundary([2], [0])])
        with self.assertRaises(ValueError):
            align(x * np.nan, [0], [])
        with self.assertRaises(ValueError):
            align(x, [0, 0], [])
