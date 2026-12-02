"""Offline ranking & business guardrail metrics (Section 4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score

from etsy_search_ranking.data.synthetic_etsy import RankingDataset


@dataclass(frozen=True)
class OfflineMetricsReport:
    """Pre-registered offline evaluation metrics for a ranker."""

    model_name: str
    ndcg_at_10: float
    ndcg_at_5: float
    ipw_ndcg_at_10: float
    auc_pr: float
    top10_purchase_rate: float
    top10_revenue_per_query: float
    segment_ndcg_at_10: Dict[str, float]


def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    """Compute NDCG@k for a single query."""
    if len(y_true) == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")[:k]
    gains = np.power(2.0, y_true[order]) - 1.0
    discounts = np.log2(np.arange(2, len(order) + 2))
    dcg = float(np.sum(gains / discounts))

    ideal_order = np.argsort(-y_true, kind="mergesort")[:k]
    ideal_gains = np.power(2.0, y_true[ideal_order]) - 1.0
    idcg = float(np.sum(ideal_gains / np.log2(np.arange(2, len(ideal_order) + 2))))
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def per_query_ndcg(
    dataset: RankingDataset,
    scores: np.ndarray,
    k: int = 10,
    ipw_weights: Optional[np.ndarray] = None,
    use_true_utility: bool = False,
) -> np.ndarray:
    """Compute per-query NDCG@k across all queries in the dataset."""
    groups = dataset.iter_query_groups()
    values = np.zeros(len(groups), dtype=np.float64)

    for q_idx, (_qid, idx) in enumerate(groups):
        if use_true_utility:
            # Map continuous latent utility to non-negative graded relevance [0, 3]
            u = dataset.true_utility[idx]
            y_q = np.clip((u - np.min(u)) / (np.ptp(u) + 1e-8) * 3.0, 0.0, 3.0)
        else:
            y_q = dataset.relevance_labels[idx].astype(np.float64)
            if ipw_weights is not None:
                y_q = y_q * np.sqrt(ipw_weights[idx])
        values[q_idx] = ndcg_at_k(y_q, scores[idx], k=k)
    return values


def evaluate_ranker(
    dataset: RankingDataset,
    scores: np.ndarray,
    model_name: str,
    ipw_weights: Optional[np.ndarray] = None,
) -> OfflineMetricsReport:
    """Evaluate a ranker on all pre-registered offline relevance and guardrail metrics."""
    # Use true latent utility for unbiased offline ground-truth NDCG@k alongside IPW-click NDCG@10
    ndcg10_arr = per_query_ndcg(dataset, scores, k=10, use_true_utility=True)
    ndcg5_arr = per_query_ndcg(dataset, scores, k=5, use_true_utility=True)
    ipw_ndcg10_arr = per_query_ndcg(
        dataset, scores, k=10, ipw_weights=ipw_weights, use_true_utility=False
    )

    y_bin = (dataset.relevance_labels >= 1.0).astype(np.int64)
    auc_pr = float(average_precision_score(y_bin, scores))

    groups = dataset.iter_query_groups()
    top10_purchases = []
    top10_revs = []
    q_segments = []

    for _qid, idx in groups:
        order = np.argsort(-scores[idx], kind="mergesort")[:10]
        top_idx = idx[order]
        top10_purchases.append(float(np.mean(dataset.purchases[top_idx])))
        top10_revs.append(float(np.sum(dataset.revenue_usd[top_idx])))
        q_segments.append(str(dataset.query_segments[idx[0]]))

    q_seg_arr = np.asarray(q_segments)
    seg_ndcg: Dict[str, float] = {}
    for seg in ["head_exact", "broad_intent", "long_tail_semantic"]:
        mask = q_seg_arr == seg
        seg_ndcg[seg] = float(np.mean(ndcg10_arr[mask])) if np.any(mask) else 0.0

    return OfflineMetricsReport(
        model_name=model_name,
        ndcg_at_10=float(np.mean(ndcg10_arr)),
        ndcg_at_5=float(np.mean(ndcg5_arr)),
        ipw_ndcg_at_10=float(np.mean(ipw_ndcg10_arr)),
        auc_pr=auc_pr,
        top10_purchase_rate=float(np.mean(top10_purchases)),
        top10_revenue_per_query=float(np.mean(top10_revs)),
        segment_ndcg_at_10=seg_ndcg,
    )
