"""NEAT-IR Behavioral Fidelity Audit: Classical IR Proxy & Score-Rank Gap (Section 5.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from etsy_search_ranking.data.synthetic_etsy import CLASSICAL_IR_FEATURES, RankingDataset
from etsy_search_ranking.evaluation.metrics import ndcg_at_k


@dataclass(frozen=True)
class NeatIrReport:
    """Behavioral fidelity of a classical-IR surrogate against the black-box neural ranker."""

    score_r2: float
    mean_fidelity_ndcg10: float
    pct_queries_ndcg10_ge_095: float
    segment_fidelity_ndcg10: Dict[str, float]
    flagged_opaque_segment: str


def run_neat_ir_audit(
    train_ds: RankingDataset,
    train_neural_scores: np.ndarray,
    test_ds: RankingDataset,
    test_neural_scores: np.ndarray,
    random_seed: int = 42,
) -> NeatIrReport:
    """Fit a surrogate GBDT on classical IR features to reproduce neural ranker ordering."""
    X_train = train_ds.df[CLASSICAL_IR_FEATURES].to_numpy(dtype=np.float64)
    X_test = test_ds.df[CLASSICAL_IR_FEATURES].to_numpy(dtype=np.float64)

    surrogate = HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=5,
        learning_rate=0.06,
        random_state=random_seed,
    )
    surrogate.fit(X_train, train_neural_scores)
    surrogate_preds = surrogate.predict(X_test)

    score_r2 = float(r2_score(test_neural_scores, surrogate_preds))

    groups = test_ds.iter_query_groups()
    fidelities = []
    segments = []
    for _qid, idx in groups:
        # Treat neural ranker's induced relevance [0..3] as the target ordering
        n_q = test_neural_scores[idx]
        s_q = surrogate_preds[idx]
        pseudo_rel = np.clip((n_q - np.min(n_q)) / (np.ptp(n_q) + 1e-8) * 3.0, 0.0, 3.0)
        fidelities.append(ndcg_at_k(pseudo_rel, s_q, k=10))
        segments.append(str(test_ds.query_segments[idx[0]]))

    fid_arr = np.asarray(fidelities, dtype=np.float64)
    seg_arr = np.asarray(segments)

    seg_fid: Dict[str, float] = {}
    for seg in ["head_exact", "broad_intent", "long_tail_semantic"]:
        mask = seg_arr == seg
        seg_fid[seg] = float(np.mean(fid_arr[mask])) if np.any(mask) else 0.0

    flagged = min(seg_fid.items(), key=lambda kv: kv[1])[0]

    return NeatIrReport(
        score_r2=score_r2,
        mean_fidelity_ndcg10=float(np.mean(fid_arr)),
        pct_queries_ndcg10_ge_095=float(np.mean(fid_arr >= 0.95)),
        segment_fidelity_ndcg10=seg_fid,
        flagged_opaque_segment=flagged,
    )
