"""Tests of the nested (seed-within-setting) REML fit."""

import unittest

import numpy as np

from analysis import variance_checks as nc
from analysis import variance_reml as vc4
from analysis import variance_reml_nested as vn


class NestedVarianceTests(unittest.TestCase):
    def test_spectral_equals_dense_likelihood(self):
        y = np.random.default_rng(3).normal(size=(3, 4, 3))
        ss, df = vn.sufficient(y)
        for v in ([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0.2, 0, 0.4, 0.3], [0.8, 0, 0.2, 0, 0.1]):
            self.assertAlmostEqual(
                vn.objective(v, ss, df, *y.shape) + np.log(y.size),
                nc.dense_objective(y, np.array(v)),
                places=9,
            )

    def test_fit_matches_dense_optimisation(self):
        rng = np.random.default_rng(5)
        y = nc.simulate((0.1, 0.4, 0.2, 0.3, 0.3), 4, 5, 3, 1, rng)[0]
        gap, fitted, best = nc.dense_check(y)
        self.assertLess(gap, 1e-8)
        self.assertLessEqual(fitted, best + 1e-6)

    def test_shared_zero_equals_four_component_model(self):
        rng = np.random.default_rng(9)
        y = rng.normal(size=(2, 10, 6, 5))
        nested = vn.fit(y, fix_shared_zero=True)
        four = vc4.fit(y)
        np.testing.assert_allclose(
            nested["variance"][..., [0, 1, 2, 4]], four["variance"], atol=1e-10
        )
        np.testing.assert_allclose(nested["objective"], four["objective"], atol=1e-8)

    def test_simulation_recovery(self):
        truth, mean, se = nc.simulation_recovery((0.02, 0.3, 0.1, 0.3, 0.2), reps=500, seed=4)
        self.assertTrue(np.all(np.abs(mean - truth) < np.maximum(4 * se, 0.003)), (mean, se))

    def test_reliability_ignores_shared_shift(self):
        self.assertAlmostEqual(vn.implied_reliability([1, 9, 1, 100, 10], r=5), 2 / (2 + 2))


if __name__ == "__main__":
    unittest.main()
