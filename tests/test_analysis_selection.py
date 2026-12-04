"""Controls for seed-reliability extrapolation, selection and Fisher adjustment."""

import unittest

import numpy as np
from scipy.stats import rankdata

from analysis import selection as study


class RemainingAnalysisTests(unittest.TestCase):
    def test_spearman_brown_formula_and_invalid_negative(self):
        np.testing.assert_allclose(
            study.sb_reliability(np.array([0.0, 0.5, 1.0])), [0.0, 2 / 3, 1.0]
        )
        self.assertTrue(np.isnan(study.sb_reliability(-0.1)))

    def test_partial_spearman_against_independent_least_squares(self):
        rng = np.random.default_rng(93)
        x, y, z = rng.normal(size=(3, 10))
        design = np.column_stack([np.ones(10), rankdata(z)])
        rx = rankdata(x) - design @ np.linalg.lstsq(design, rankdata(x), rcond=None)[0]
        ry = rankdata(y) - design @ np.linalg.lstsq(design, rankdata(y), rcond=None)[0]
        self.assertAlmostEqual(study.partial_spearman(x, y, z), np.corrcoef(rx, ry)[0, 1])
        self.assertTrue(np.isnan(study.partial_spearman(x, y, np.ones(10))))

    def test_target_residual_matches_ols(self):
        rng = np.random.default_rng(5)
        source, target = rng.normal(size=(2, 10))
        design = np.column_stack([np.ones(10), source])
        expected = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
        np.testing.assert_allclose(study.residual(source, target), expected, atol=1e-14)

    def test_random_selection_and_ties(self):
        target = np.arange(10) / 10
        random = study.selection_stats(np.zeros(10), target)
        self.assertTrue(np.isnan(random[0]))
        self.assertAlmostEqual(random[1], 0.1)
        self.assertAlmostEqual(random[2], 0.45)
        score = np.zeros(10)
        score[8:] = 1
        selected = study.selection_stats(score, target)
        self.assertAlmostEqual(selected[1], 0.5)
        self.assertAlmostEqual(selected[2], 0.05)


if __name__ == "__main__":
    unittest.main()
