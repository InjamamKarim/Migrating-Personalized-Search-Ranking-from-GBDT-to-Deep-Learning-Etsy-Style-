"""Unit tests for paired statistical significance testing and Holm-Bonferroni correction."""

import unittest
import numpy as np

from etsy_search_ranking.evaluation.statistical_tests import (
    bootstrap_ci,
    compare_rankers,
    holm_bonferroni,
    paired_sign_flip_permutation_test,
)


class TestStatisticalTests(unittest.TestCase):
    def test_significant_lift_detected(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.uniform(0.60, 0.70, size=200)
        better = baseline + rng.normal(0.04, 0.02, size=200)
        no_diff = baseline + rng.normal(0.0, 0.02, size=200)

        results = compare_rankers(
            baseline_ndcg=baseline,
            candidates={"no_diff": no_diff, "better": better},
            min_relative_lift=0.01,
            bootstrap_resamples=500,
            permutation_resamples=500,
            seed=42,
        )
        res_map = {r.candidate_name: r for r in results}
        self.assertTrue(res_map["better"].passes_significance)
        self.assertFalse(res_map["no_diff"].passes_significance)

    def test_holm_bonferroni_monotonicity(self) -> None:
        adj = holm_bonferroni([0.01, 0.04, 0.20])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[1], 0.08)
        self.assertAlmostEqual(adj[2], 0.20)

    def test_bootstrap_and_permutation_bounds(self) -> None:
        diffs = np.full(50, 0.05)
        low, high = bootstrap_ci(diffs, n_resamples=200, seed=1)
        p_val = paired_sign_flip_permutation_test(diffs, n_resamples=200, seed=1)
        self.assertAlmostEqual(low, 0.05)
        self.assertAlmostEqual(high, 0.05)
        self.assertLess(p_val, 0.01)


if __name__ == "__main__":
    unittest.main()
