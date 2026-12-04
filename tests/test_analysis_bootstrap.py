"""Check paired hierarchical resampling, seed partitions and score orientation."""

import unittest

import numpy as np

from analysis import bootstrap as check


class FourCheckTests(unittest.TestCase):
    def test_cluster_point_weights_and_reproducible_paired_draws(self):
        contexts = [
            ("a", "x", "1"),
            ("a", "x", "2"),
            ("a", "x", "3"),
            ("a", "y", "1"),
            ("b", "z", "1"),
        ]
        point, draws = check.weights(contexts, repetitions=30, seed=7)
        np.testing.assert_allclose(point, [1 / 12, 1 / 12, 1 / 12, 1 / 4, 1 / 2])
        np.testing.assert_allclose(draws.sum(axis=1), 1)
        _, repeat = check.weights(contexts, repetitions=30, seed=7)
        np.testing.assert_array_equal(draws, repeat)
        values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        np.testing.assert_array_equal(draws @ values - draws @ values, np.zeros(30))
        self.assertEqual(check.interval(np.zeros(30)), {"ci_low": 0.0, "ci_high": 0.0})

    def test_exactly_ten_disjoint_two_three_partitions(self):
        self.assertEqual(len(check.PARTITIONS), 10)
        self.assertEqual(len({left for left, right in check.PARTITIONS}), 10)
        for left, right in check.PARTITIONS:
            self.assertEqual((len(left), len(right)), (2, 3))
            self.assertFalse(set(left) & set(right))
            self.assertEqual(set(left) | set(right), set(range(5)))

    def test_perfect_reliability_and_undefined_constant(self):
        matrix = np.repeat(np.linspace(0.01, 0.1, 10)[:, None], 5, axis=1)
        for left, right in check.PARTITIONS:
            x, y = matrix[:, left].mean(axis=1), matrix[:, right].mean(axis=1)
            self.assertAlmostEqual(check.finite_rho(x, y), 1.0)
            self.assertAlmostEqual(check.finite_pearson(x, y), 1.0)
        self.assertTrue(np.isnan(check.finite_rho(np.ones(10), np.arange(10))))

    def test_sign_convention(self):
        source = np.repeat(0.9, 10)
        target = np.linspace(0.1, 0.8, 10)
        score = np.linspace(0, 1, 10)
        self.assertAlmostEqual(check.finite_rho(score, target - source), 1.0)
        self.assertAlmostEqual(check.finite_rho(score, source - target), -1.0)
        self.assertAlmostEqual(check.finite_rho(1 - score, target - source), -1.0)


if __name__ == "__main__":
    unittest.main()
