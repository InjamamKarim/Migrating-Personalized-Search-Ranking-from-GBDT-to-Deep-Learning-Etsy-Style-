"""Attention-based explanation extraction & latency audit (Section 5.3)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import numpy as np

from etsy_search_ranking.data.synthetic_etsy import RankingDataset
from etsy_search_ranking.models.neural_ranker import FEATURE_GROUP_NAMES, UnifiedNeuralRanker


@dataclass(frozen=True)
class AttentionAuditReport:
    """Mean feature-group attention weights & analyst explanation latency."""

    mean_group_attention: Dict[str, float]
    segment_attention: Dict[str, Dict[str, float]]
    mean_explanation_latency_ms: float


def run_attention_audit(
    ranker: UnifiedNeuralRanker,
    dataset: RankingDataset,
    max_queries: int = 50,
) -> AttentionAuditReport:
    """Measure feature-group attention weights across segments and explanation latency."""
    groups = dataset.iter_query_groups()[:max_queries]

    # Warm-up
    _ = ranker.predict_attention_weights(dataset.all_neural_features[groups[0][1]])

    latencies_ms = []
    all_attn = {name: [] for name in FEATURE_GROUP_NAMES}
    seg_attn: Dict[str, Dict[str, list[float]]] = {}

    for _qid, idx in groups:
        seg = str(dataset.query_segments[idx[0]])
        t0 = time.perf_counter()
        attn = ranker.predict_attention_weights(dataset.all_neural_features[idx])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for name in FEATURE_GROUP_NAMES:
            val = float(np.mean(attn[name]))
            all_attn[name].append(val)
            seg_attn.setdefault(seg, {}).setdefault(name, []).append(val)

    return AttentionAuditReport(
        mean_group_attention={name: float(np.mean(vals)) for name, vals in all_attn.items()},
        segment_attention={
            seg: {name: float(np.mean(vals)) for name, vals in gdict.items()}
            for seg, gdict in seg_attn.items()
        },
        mean_explanation_latency_ms=float(np.mean(latencies_ms)),
    )
