"""Validate balanced REML against dense covariance algebra and numerical fitting."""

import unittest

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from analysis import variance_reml as vc


def dense_objective(y, components):
    a, b, r = y.shape
    i, j, k = np.indices(y.shape)
    encoder, setting, cell = i.ravel(), j.ravel(), (i * b + j).ravel()
    cov = (
        components[0] * (encoder[:, None] == encoder[None, :])
        + components[1] * (setting[:, None] == setting[None, :])
        + components[2] * (cell[:, None] == cell[None, :])
        + components[3] * np.eye(y.size)
    )
    factor = cho_factor(cov)
    one = np.ones(y.size)
    inverse_one = cho_solve(factor, one)
    inverse_y = cho_solve(factor, y.ravel())
    return (
        2 * np.log(np.diag(factor[0])).sum()
        + np.log(one @ inverse_one)
        + y.ravel() @ inverse_y
        - (one @ inverse_y) ** 2 / (one @ inverse_one)
    )


class VarianceComponentTests(unittest.TestCase):
    def test_spectral_likelihood_equals_full_crossed_covariance(self):
        y = np.random.default_rng(8).normal(size=(3, 4, 3))
        ss, df, ms = vc.anova_sufficient(y)
        for components in ([0.1, 0.2, 0.3, 0.4], [0, 0.2, 0, 0.4], [0.8, 0, 0.2, 0.1]):
            eigenvalues = vc.spectral_variances(components, *y.shape)
            spectral = (df * np.log(eigenvalues) + ss / eigenvalues).sum() + np.log(y.size)
            self.assertAlmostEqual(spectral, dense_objective(y, components), places=10)

    def test_reml_matches_independent_dense_likelihood_optimization(self):
        rng = np.random.default_rng(27)
        y = (
            rng.normal(size=(4, 1, 1)) * 0.7
            + rng.normal(size=(1, 5, 1)) * 0.9
            + rng.normal(size=(4, 5, 1)) * 0.4
            + rng.normal(size=(4, 5, 3)) * 0.6
        )
        result = vc.fit(y)
        candidates = []
        for start in ([0.3, 0.5, 0.1, 0.4], [0.01, 0.01, 0.01, 0.3]):
            candidates.append(
                minimize(
                    lambda x: dense_objective(y, x),
                    start,
                    bounds=[(0, None)] * 3 + [(1e-8, None)],
                    method="L-BFGS-B",
                    options={"ftol": 1e-13, "gtol": 1e-7},
                )
            )
        best = min(candidates, key=lambda x: x.fun)
        self.assertLessEqual(result["objective"] + np.log(y.size), best.fun + 1e-7)
        np.testing.assert_allclose(result["variance"], best.x, atol=2e-5, rtol=2e-4)

    def test_positive_moments_and_boundary_pooling(self):
        a, b, r = 10, 12, 5
        df = np.array([a - 1, b - 1, (a - 1) * (b - 1), a * b * (r - 1)])
        ms = np.array([12.0, 9.0, 4.0, 1.0])
        estimated, _ = vc.reml_from_sufficient(ms * df, df, a, b, r)
        np.testing.assert_allclose(estimated, vc.moments(ms, a, b, r))
        ms = np.array([0.5, 9.0, 4.0, 1.0])
        estimated, _ = vc.reml_from_sufficient(ms * df, df, a, b, r)
        self.assertEqual(estimated[0], 0.0)
        self.assertTrue((estimated >= 0).all())

    def test_batch_bootstraps_equal_separate_fits(self):
        rng = np.random.default_rng(39)
        y = rng.normal(size=(2, 3, 4, 3))
        batched = vc.fit(y)
        for i in range(2):
            np.testing.assert_allclose(batched["variance"][i], vc.fit(y[i])["variance"])
            self.assertAlmostEqual(batched["shares"][i].sum(), 1.0)
            self.assertAlmostEqual(batched["anova_shares"][i].sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
