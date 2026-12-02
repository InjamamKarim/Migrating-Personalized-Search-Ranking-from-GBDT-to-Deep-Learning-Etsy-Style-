"""Offline metrics, paired statistical significance testing, and online experimentation."""

from .metrics import OfflineMetricsReport, evaluate_ranker, ndcg_at_k, per_query_ndcg
from .online_experiments import (
    ABTestResult,
    InterleavingResult,
    OnlineLaunchDecision,
    evaluate_online_launch_rule,
    run_ab_test_simulation,
    run_team_draft_interleaving,
)
from .statistical_tests import (
    PairwiseSignificanceResult,
    bootstrap_ci,
    compare_rankers,
    estimate_required_queries,
    holm_bonferroni,
    paired_sign_flip_permutation_test,
)

__all__ = [
    "ABTestResult",
    "InterleavingResult",
    "OfflineMetricsReport",
    "OnlineLaunchDecision",
    "PairwiseSignificanceResult",
    "bootstrap_ci",
    "compare_rankers",
    "estimate_required_queries",
    "evaluate_online_launch_rule",
    "evaluate_ranker",
    "holm_bonferroni",
    "ndcg_at_k",
    "paired_sign_flip_permutation_test",
    "per_query_ndcg",
    "run_ab_test_simulation",
    "run_team_draft_interleaving",
]
