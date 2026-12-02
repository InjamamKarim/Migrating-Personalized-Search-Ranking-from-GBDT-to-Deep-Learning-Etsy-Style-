"""Paired non-parametric statistical significance testing for IR (Section 4.2, rankkit-compatible)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class PairwiseSignificanceResult:
    """Statistical comparison between a candidate ranker and the GBDT baseline."""

    candidate_name: str
    baseline_mean_ndcg: float
    candidate_mean_ndcg: float
    mean_diff: float
    relative_lift: float
    ci_95_low: float
    ci_95_high: float
    permutation_p_value: float
    holm_adjusted_p_value: float
    passes_min_effect: bool
    passes_significance: bool
    required_queries_80pct_power: int


def bootstrap_ci(
    diffs: np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute percentile bootstrap confidence interval on per-query metric differences."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def paired_sign_flip_permutation_test(
    diffs: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> float:
    """One-sided paired sign-flip permutation test (H0: candidate <= baseline)."""
    rng = np.random.default_rng(seed)
    observed = float(np.mean(diffs))
    n = len(diffs)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_val = float((np.sum(perm_means >= observed) + 1.0) / (n_resamples + 1.0))
    return p_val


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down correction for multiple pairwise comparisons."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def estimate_required_queries(
    diffs: np.ndarray,
    target_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Normal-approximation sample size planning for paired query evaluation."""
    std = float(np.std(diffs, ddof=1))
    if std <= 1e-8 or target_effect <= 0.0:
        return len(diffs)
    z_alpha = float(norm.ppf(1.0 - alpha))
    z_beta = float(norm.ppf(power))
    n_req = int(np.ceil(((z_alpha + z_beta) * std / target_effect) ** 2))
    return max(n_req, 1)


def compare_rankers(
    baseline_ndcg: np.ndarray,
    candidates: Dict[str, np.ndarray],
    min_relative_lift: float = 0.01,
    alpha: float = 0.05,
    bootstrap_resamples: int = 2000,
    permutation_resamples: int = 2000,
    seed: int = 42,
) -> List[PairwiseSignificanceResult]:
    """Run paired permutation tests, bootstrap CIs, and Holm-Bonferroni correction across candidates."""
    baseline_mean = float(np.mean(baseline_ndcg))
    raw_results = []
    p_vals = []

    for idx, (name, cand_ndcg) in enumerate(candidates.items()):
        diffs = cand_ndcg - baseline_ndcg
        mean_diff = float(np.mean(diffs))
        rel_lift = mean_diff / max(baseline_mean, 1e-8)
        ci_low, ci_high = bootstrap_ci(
            diffs, n_resamples=bootstrap_resamples, alpha=alpha, seed=seed + idx
        )
        p_val = paired_sign_flip_permutation_test(
            diffs, n_resamples=permutation_resamples, seed=seed + idx
        )
        req_q = estimate_required_queries(
            diffs,
            target_effect=max(baseline_mean * min_relative_lift, 1e-4),
            alpha=alpha,
        )
        raw_results.append((name, float(np.mean(cand_ndcg)), mean_diff, rel_lift, ci_low, ci_high, p_val, req_q))
        p_vals.append(p_val)

    adj_p_vals = holm_bonferroni(p_vals)
    final_results: List[PairwiseSignificanceResult] = []
    for (name, cand_mean, mean_diff, rel_lift, ci_low, ci_high, p_val, req_q), adj_p in zip(
        raw_results, adj_p_vals
    ):
        passes_effect = rel_lift >= min_relative_lift
        passes_sig = (adj_p < alpha) and (ci_low > 0.0) and passes_effect
        final_results.append(
            PairwiseSignificanceResult(
                candidate_name=name,
                baseline_mean_ndcg=baseline_mean,
                candidate_mean_ndcg=cand_mean,
                mean_diff=mean_diff,
                relative_lift=rel_lift,
                ci_95_low=ci_low,
                ci_95_high=ci_high,
                permutation_p_value=p_val,
                holm_adjusted_p_value=adj_p,
                passes_min_effect=passes_effect,
                passes_significance=passes_sig,
                required_queries_80pct_power=req_q,
            )
        )
    return final_results
