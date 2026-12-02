"""End-to-end serving latency benchmarking (<250 ms p99, majority <75 ms)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import numpy as np

from etsy_search_ranking.data.synthetic_etsy import RankingDataset


@dataclass(frozen=True)
class LatencyReport:
    """Latency percentiles and production SLA compliance summary."""

    model_name: str
    p50_ms: float
    p95_ms: float
    p99_ms: float
    pct_under_75ms: float
    passes_p99_sla: bool
    passes_majority_sla: bool


def benchmark_serving_latency(
    model: object,
    dataset: RankingDataset,
    model_name: str,
    max_p99_ms: float = 250.0,
    majority_target_ms: float = 75.0,
    max_queries: int = 100,
    overhead_ms: float = 0.0,
) -> LatencyReport:
    """Measure per-query inference latency across individual queries."""
    groups = dataset.iter_query_groups()[:max_queries]

    # Warm-up pass
    first_idx = groups[0][1]
    sub_warmup = _slice_dataset(dataset, first_idx)
    _ = model.predict(sub_warmup)

    latencies_ms = []
    for _qid, idx in groups:
        sub_ds = _slice_dataset(dataset, idx)
        t0 = time.perf_counter()
        _ = model.predict(sub_ds)
        dt_ms = (time.perf_counter() - t0) * 1000.0 + overhead_ms
        latencies_ms.append(dt_ms)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    pct_under_75 = float(np.mean(arr < majority_target_ms))

    return LatencyReport(
        model_name=model_name,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        pct_under_75ms=pct_under_75,
        passes_p99_sla=p99 < max_p99_ms,
        passes_majority_sla=pct_under_75 > 0.50,
    )


def _slice_dataset(dataset: RankingDataset, idx: np.ndarray) -> RankingDataset:
    """Create a lightweight single-query RankingDataset view for latency timing."""
    return RankingDataset(
        df=dataset.df.iloc[idx],
        tabular_features=dataset.tabular_features[idx],
        session_features=dataset.session_features[idx],
        query_embeddings=dataset.query_embeddings[idx],
        listing_embeddings=dataset.listing_embeddings[idx],
        multimodal_embeddings=dataset.multimodal_embeddings[idx],
        all_neural_features=dataset.all_neural_features[idx],
        query_ids=dataset.query_ids[idx],
        query_segments=dataset.query_segments[idx],
        logged_positions=dataset.logged_positions[idx],
        is_random_slice=dataset.is_random_slice[idx],
        clicks=dataset.clicks[idx],
        purchases=dataset.purchases[idx],
        relevance_labels=dataset.relevance_labels[idx],
        true_utility=dataset.true_utility[idx],
        prices_usd=dataset.prices_usd[idx],
        revenue_usd=dataset.revenue_usd[idx],
        seasonality_windows=dataset.seasonality_windows[idx],
    )
