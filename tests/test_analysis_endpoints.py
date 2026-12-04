"""Numerical checks of the within-setting endpoint statistics and their aggregation."""

import unittest

import numpy as np
from scipy.stats import rankdata, spearmanr

from analysis import endpoints


class RobustnessEndpointTests(unittest.TestCase):
    def test_matches_independent_scipy_and_ols_computations(self):
        rng = np.random.default_rng(19)
        source = rng.uniform(0.3, 0.95, 10)
        target = 0.4 * source + rng.normal(0, 0.2, 10)
        scores = rng.normal(size=(4, 10))
        results, residual, retention = endpoints.endpoint_values(scores, source, target)
        design = np.column_stack([np.ones(10), source])
        expected_residual = target - design @ np.linalg.lstsq(design, target, rcond=None)[0]
        np.testing.assert_allclose(residual, expected_residual, atol=1e-14)
        np.testing.assert_allclose(retention, target / source)
        for i, score in enumerate(scores):
            for endpoint, outcome in [
                ("negative_drop_rho", target - source),
                ("source_adjusted_rho", expected_residual),
                ("retention_rho", target / source),
                ("target_rho", target),
            ]:
                self.assertAlmostEqual(results[endpoint][i], spearmanr(score, outcome).statistic)
            ranked_design = np.column_stack([np.ones(10), rankdata(source)])
            sx = (
                rankdata(score)
                - ranked_design @ np.linalg.lstsq(ranked_design, rankdata(score), rcond=None)[0]
            )
            ty = (
                rankdata(target)
                - ranked_design @ np.linalg.lstsq(ranked_design, rankdata(target), rcond=None)[0]
            )
            self.assertAlmostEqual(results["partial_spearman"][i], np.corrcoef(sx, ty)[0, 1])

    def test_constant_and_zero_cases_remain_undefined(self):
        source = np.arange(10, dtype=float) / 10
        scores = np.array([source, np.ones(10)])
        results, residual, retention = endpoints.endpoint_values(scores, source, source + 0.1)
        self.assertTrue(np.isnan(retention[0]))
        self.assertTrue(np.isnan(results["negative_drop_rho"]).all())
        self.assertTrue(np.isnan(results["source_adjusted_rho"]).all())
        self.assertTrue(np.isnan(results["partial_spearman"]).all())
        self.assertTrue(np.isnan(results["retention_rho"]).all())
        self.assertAlmostEqual(results["target_rho"][0], 1.0)
        self.assertTrue(np.isnan(results["target_rho"][1]))

    def test_ties_use_average_ranks(self):
        source = np.linspace(0.3, 0.8, 10)
        target = np.array([0.1, 0.1, 0.2, 0.4, 0.3, 0.5, 0.5, 0.4, 0.9, 0.8])
        scores = np.array([[1, 1, 2, 2, 5, 6, 7, 8, 8, 8]], dtype=float)
        results, _, _ = endpoints.endpoint_values(scores, source, target)
        self.assertAlmostEqual(results["target_rho"][0], spearmanr(scores[0], target).statistic)

    def test_unequal_setting_counts_do_not_reweight_targets_tasks_or_heads(self):
        rows = []
        for head in endpoints.HEAD_NAMES:
            for task in range(8):
                for target, values in [("a", [0.0, 0.0, 0.0]), ("b", [1.0])]:
                    for v, value in enumerate(values):
                        rows.append(
                            dict(
                                head=head,
                                task=str(task),
                                target=target,
                                validation=str(v),
                                metric="score",
                                **{endpoint: value for endpoint in endpoints.ENDPOINTS},
                            )
                        )
        task_rows, summaries = endpoints.aggregate(rows)
        self.assertTrue(all(row["target_rho"] == 0.5 for row in task_rows + summaries))


if __name__ == "__main__":
    unittest.main()
