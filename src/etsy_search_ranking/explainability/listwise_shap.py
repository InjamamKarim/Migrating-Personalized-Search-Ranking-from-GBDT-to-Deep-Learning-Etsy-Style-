"""Listwise RankingSHAP & Local Counterfactual Explanations (Sections 5.2 & 5.4)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.stats import kendalltau

from etsy_search_ranking.data.synthetic_etsy import RankingDataset
from etsy_search_ranking.models.neural_ranker import FEATURE_GROUP_NAMES, UnifiedNeuralRanker


@dataclass(frozen=True)
class ListwiseShapReport:
    """Listwise Shapley feature-group attributions measuring rank-order impact."""

    group_shapley_values: Dict[str, float]
    normalized_importance: Dict[str, float]
    n_queries_explained: int


@dataclass(frozen=True)
class CounterfactualExplanation:
    """Minimal feature perturbation restoring a listing to a target rank."""

    query_id: int
    listing_index_in_query: int
    original_rank: int
    target_rank: int
    achieved_rank: int
    original_price_usd: float
    counterfactual_price_usd: float
    original_seller_quality: float
    counterfactual_seller_quality: float
    feasible: bool


def _rank_displacement(base_scores: np.ndarray, perturbed_scores: np.ndarray) -> float:
    """Listwise value function: 1 - Kendall's tau (0 = identical order, 1+ = large shift)."""
    tau, _ = kendalltau(base_scores, perturbed_scores)
    if np.isnan(tau):
        return 0.0
    return float(1.0 - tau)


def compute_listwise_shap(
    ranker: UnifiedNeuralRanker,
    dataset: RankingDataset,
    max_queries: int = 30,
) -> ListwiseShapReport:
    """Compute exact 4-player Shapley values over feature groups using listwise rank displacement."""
    groups = dataset.iter_query_groups()[:max_queries]
    n_players = len(FEATURE_GROUP_NAMES)
    baseline_means = np.mean(dataset.all_neural_features, axis=0)

    shap_totals = np.zeros(n_players, dtype=np.float64)

    for _qid, idx in groups:
        X_q = dataset.all_neural_features[idx].copy()
        full_scores = ranker.predict_raw(X_q)

        # Evaluate all 2^4 coalitions
        coalition_vals: Dict[int, float] = {}
        for mask in range(1 << n_players):
            if mask == 0:
                coalition_vals[mask] = 0.0
                continue
            X_masked = np.tile(baseline_means, (len(idx), 1))
            for g_i in range(n_players):
                if mask & (1 << g_i):
                    s, e = ranker.group_slices[g_i]
                    X_masked[:, s:e] = X_q[:, s:e]
            scores_m = ranker.predict_raw(X_masked)
            # Value v(S) = 1 - displacement(full, S) -> higher means closer to full ranking
            coalition_vals[mask] = 1.0 - _rank_displacement(full_scores, scores_m)

        # Exact Shapley formula for n=4 players
        for i in range(n_players):
            phi_i = 0.0
            for mask in range(1 << n_players):
                if mask & (1 << i):
                    continue
                s_size = bin(mask).count("1")
                weight = (
                    math.factorial(s_size)
                    * math.factorial(n_players - s_size - 1)
                    / math.factorial(n_players)
                )
                phi_i += weight * (coalition_vals[mask | (1 << i)] - coalition_vals[mask])
            shap_totals[i] += max(phi_i, 0.0)

    mean_shap = shap_totals / max(len(groups), 1)
    total = float(np.sum(mean_shap)) + 1e-12
    return ListwiseShapReport(
        group_shapley_values={
            name: float(mean_shap[i]) for i, name in enumerate(FEATURE_GROUP_NAMES)
        },
        normalized_importance={
            name: float(mean_shap[i] / total) for i, name in enumerate(FEATURE_GROUP_NAMES)
        },
        n_queries_explained=len(groups),
    )


def find_counterfactual_adjustment(
    ranker: UnifiedNeuralRanker,
    dataset: RankingDataset,
    query_pos_in_split: int = 0,
    target_rank: int = 3,
) -> CounterfactualExplanation:
    """Find minimal seller_quality / price adjustment to move a mid-ranked listing to top-3."""
    qid, idx = dataset.iter_query_groups()[query_pos_in_split]
    X_q = dataset.all_neural_features[idx].copy()
    scores = ranker.predict_raw(X_q)
    order = np.argsort(-scores, kind="mergesort")

    # Pick a listing currently around rank 6..10
    pick_pos = min(6, len(order) - 1)
    item_local_idx = int(order[pick_pos])
    orig_rank = pick_pos + 1

    # Tabular indices: price_usd=5, seller_quality=7
    orig_price = float(X_q[item_local_idx, 5])
    orig_quality = float(X_q[item_local_idx, 7])

    best_rank = orig_rank
    best_price = orig_price
    best_quality = orig_quality
    feasible = False

    # Grid search minimal perturbation in seller_quality (+) and price (-)
    for q_delta in np.linspace(0.0, 0.45, 10):
        for p_mult in np.linspace(1.0, 0.65, 8):
            X_try = X_q.copy()
            cand_q = min(1.0, orig_quality + q_delta)
            cand_p = max(5.0, orig_price * p_mult)
            X_try[item_local_idx, 7] = cand_q
            X_try[item_local_idx, 5] = cand_p
            new_scores = ranker.predict_raw(X_try)
            new_rank = int(np.sum(new_scores > new_scores[item_local_idx])) + 1
            if new_rank <= target_rank:
                best_rank = new_rank
                best_price = float(cand_p)
                best_quality = float(cand_q)
                feasible = True
                break
        if feasible:
            break

    return CounterfactualExplanation(
        query_id=int(qid),
        listing_index_in_query=item_local_idx,
        original_rank=orig_rank,
        target_rank=target_rank,
        achieved_rank=best_rank,
        original_price_usd=orig_price,
        counterfactual_price_usd=best_price,
        original_seller_quality=orig_quality,
        counterfactual_seller_quality=best_quality,
        feasible=feasible,
    )
