"""Synthetic Etsy-style search ranking dataset with 4 feature layers & position bias."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from etsy_search_ranking.config import DataConfig

TABULAR_FEATURE_NAMES: List[str] = [
    "bm25_score",
    "tfidf_cosine",
    "query_term_coverage",
    "hist_ctr",
    "hist_cvr",
    "price_usd",
    "price_rank_in_query",
    "seller_quality",
]

CLASSICAL_IR_FEATURES: List[str] = [
    "bm25_score",
    "tfidf_cosine",
    "query_term_coverage",
    "hist_ctr",
    "seller_quality",
    "price_rank_in_query",
]

SESSION_FEATURE_NAMES: List[str] = [
    "session_click_count",
    "session_category_affinity",
    "session_price_anchor_ratio",
    "short_term_intent_sim",
]


@dataclass
class RankingDataset:
    """Container for query-grouped ranking data across all 4 feature layers."""

    df: pd.DataFrame
    tabular_features: np.ndarray
    session_features: np.ndarray
    query_embeddings: np.ndarray
    listing_embeddings: np.ndarray
    multimodal_embeddings: np.ndarray
    all_neural_features: np.ndarray
    query_ids: np.ndarray
    query_segments: np.ndarray
    logged_positions: np.ndarray
    is_random_slice: np.ndarray
    clicks: np.ndarray
    purchases: np.ndarray
    relevance_labels: np.ndarray
    true_utility: np.ndarray
    prices_usd: np.ndarray
    revenue_usd: np.ndarray
    seasonality_windows: np.ndarray

    def iter_query_groups(self) -> List[Tuple[int, np.ndarray]]:
        """Return (query_id, row_indices) pairs preserving query grouping."""
        order = np.argsort(self.query_ids, kind="stable")
        q_sorted = self.query_ids[order]
        unique_q, split_idx = np.unique(q_sorted, return_index=True)
        groups = np.split(order, split_idx[1:])
        return list(zip(unique_q.tolist(), groups))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _generate_split(
    rng: np.random.Generator,
    n_queries: int,
    candidates_per_query: int,
    embedding_dim: int,
    multimodal_dim: int,
    random_exploration_fraction: float,
    position_bias_eta: float,
    query_id_offset: int = 0,
) -> RankingDataset:
    n_rows = n_queries * candidates_per_query
    query_ids = np.repeat(np.arange(query_id_offset, query_id_offset + n_queries), candidates_per_query)

    # Query segments: head_exact (35%), broad_intent (40%), long_tail_semantic (25%)
    seg_choices = np.array(["head_exact", "broad_intent", "long_tail_semantic"])
    q_seg_idx = rng.choice(3, size=n_queries, p=[0.35, 0.40, 0.25])
    query_segments = np.repeat(seg_choices[q_seg_idx], candidates_per_query)

    # Multi-window seasonality (3 time windows)
    q_season = rng.choice(3, size=n_queries, p=[0.33, 0.34, 0.33])
    seasonality_windows = np.repeat(q_season, candidates_per_query)

    # Counterfactual random exploration slice (e.g., 5% of queries)
    q_is_rand = rng.random(n_queries) < random_exploration_fraction
    is_random_slice = np.repeat(q_is_rand, candidates_per_query)

    # Latent query intent & visual style vectors
    q_emb_base = rng.normal(0.0, 1.0, size=(n_queries, embedding_dim))
    q_emb_base /= np.linalg.norm(q_emb_base, axis=1, keepdims=True) + 1e-8
    query_embeddings = np.repeat(q_emb_base, candidates_per_query, axis=0)

    q_visual = rng.normal(0.0, 1.0, size=(n_queries, multimodal_dim))
    q_visual /= np.linalg.norm(q_visual, axis=1, keepdims=True) + 1e-8
    q_visual_rep = np.repeat(q_visual, candidates_per_query, axis=0)

    # Listing embeddings & multimodal embeddings (some correlated with query, some noise)
    l_emb_raw = 0.45 * query_embeddings + rng.normal(0.0, 0.85, size=(n_rows, embedding_dim))
    listing_embeddings = l_emb_raw / (np.linalg.norm(l_emb_raw, axis=1, keepdims=True) + 1e-8)

    mm_raw = 0.40 * q_visual_rep + rng.normal(0.0, 0.90, size=(n_rows, multimodal_dim))
    multimodal_embeddings = mm_raw / (np.linalg.norm(mm_raw, axis=1, keepdims=True) + 1e-8)

    # Semantic & multimodal affinities (hard for GBDT without raw embedding ingestion)
    semantic_sim = np.sum(query_embeddings * listing_embeddings, axis=1)
    multimodal_sim = np.sum(q_visual_rep * multimodal_embeddings, axis=1)

    # Engineered tabular features (Layer 1)
    bm25_score = np.clip(rng.normal(2.2, 0.9, size=n_rows) + 0.5 * semantic_sim, 0.0, 6.0)
    tfidf_cosine = np.clip(0.35 + 0.20 * (bm25_score / 6.0) + rng.normal(0.0, 0.12, size=n_rows), 0.0, 1.0)
    query_term_coverage = np.clip(0.45 + 0.30 * (bm25_score / 6.0) + rng.normal(0.0, 0.15, size=n_rows), 0.0, 1.0)
    seller_quality = np.clip(rng.beta(5.0, 2.0, size=n_rows), 0.1, 1.0)

    # Price distribution (Etsy handmade/vintage range: $8 - $220)
    prices_usd = np.clip(np.exp(rng.normal(3.4, 0.65, size=n_rows)), 8.0, 250.0)
    price_rank_in_query = np.zeros(n_rows, dtype=np.float64)
    for q_idx in range(n_queries):
        s = q_idx * candidates_per_query
        e = s + candidates_per_query
        order = np.argsort(np.argsort(prices_usd[s:e]))
        price_rank_in_query[s:e] = order / max(candidates_per_query - 1, 1)

    hist_ctr = np.clip(
        0.04 + 0.08 * _sigmoid(bm25_score - 2.0) + 0.04 * seller_quality + rng.normal(0.0, 0.02, size=n_rows),
        0.005,
        0.45,
    )
    hist_cvr = np.clip(
        0.02 + 0.06 * seller_quality - 0.015 * price_rank_in_query + rng.normal(0.0, 0.015, size=n_rows),
        0.002,
        0.30,
    )

    tabular_features = np.column_stack(
        [
            bm25_score,
            tfidf_cosine,
            query_term_coverage,
            hist_ctr,
            hist_cvr,
            prices_usd,
            price_rank_in_query,
            seller_quality,
        ]
    )

    # Session-context features (Layer 3)
    session_click_count = np.repeat(rng.integers(0, 12, size=n_queries), candidates_per_query).astype(np.float64)
    session_category_affinity = np.clip(0.3 + 0.4 * semantic_sim + rng.normal(0.0, 0.2, size=n_rows), 0.0, 1.0)
    user_price_anchor = np.repeat(np.exp(rng.normal(3.4, 0.45, size=n_queries)), candidates_per_query)
    session_price_anchor_ratio = np.clip(prices_usd / (user_price_anchor + 1e-6), 0.2, 4.0)
    short_term_intent_sim = np.clip(
        0.5 * semantic_sim + 0.4 * multimodal_sim + rng.normal(0.0, 0.15, size=n_rows),
        -1.0,
        1.0,
    )

    session_features = np.column_stack(
        [
            session_click_count,
            session_category_affinity,
            session_price_anchor_ratio,
            short_term_intent_sim,
        ]
    )

    # True latent relevance utility:
    # Lexical signal helps all queries; semantic + multimodal + session matter most on broad_intent & long_tail
    is_broad_or_tail = (query_segments != "head_exact").astype(np.float64)
    classical_signal = (
        0.55 * (bm25_score - 2.2)
        + 0.85 * (tfidf_cosine - 0.4)
        + 0.65 * (query_term_coverage - 0.5)
        + 1.60 * (hist_ctr - 0.08)
        + 1.40 * (seller_quality - 0.7)
        + 0.25 * (seasonality_windows - 1.0) * (hist_cvr - 0.04)
    )
    neural_signal = (
        (1.45 + 1.40 * is_broad_or_tail) * semantic_sim
        + (1.25 + 1.15 * is_broad_or_tail) * multimodal_sim
        + 0.95 * (session_category_affinity - 0.3)
        + 0.85 * short_term_intent_sim
        - 0.35 * np.abs(np.log(session_price_anchor_ratio))
    )
    true_utility = classical_signal + neural_signal + rng.normal(0.0, 0.25, size=n_rows)

    # Historical production GBDT-like logger score (relies mostly on classical tabular features)
    logger_score = classical_signal + 0.20 * semantic_sim + rng.normal(0.0, 0.30, size=n_rows)

    logged_positions = np.zeros(n_rows, dtype=np.int64)
    for q_idx in range(n_queries):
        s = q_idx * candidates_per_query
        e = s + candidates_per_query
        if q_is_rand[q_idx]:
            perm = rng.permutation(candidates_per_query)
            logged_positions[s:e] = perm + 1
        else:
            order = np.argsort(-logger_score[s:e])
            ranks = np.empty(candidates_per_query, dtype=np.int64)
            ranks[order] = np.arange(1, candidates_per_query + 1)
            logged_positions[s:e] = ranks

    # Position-biased examination & click/purchase simulation
    p_examine = np.power(logged_positions.astype(np.float64), -position_bias_eta)
    p_rel = _sigmoid(true_utility - 0.4)
    clicks = (rng.random(n_rows) < (p_examine * p_rel)).astype(np.int64)

    # Purchase conditional on click + price/quality fit (guardrail: very expensive items convert slightly less,
    # but moderate/high-quality items drive higher revenue per user)
    p_buy_given_click = _sigmoid(
        0.35 * true_utility + 0.80 * seller_quality - 0.25 * np.log(session_price_anchor_ratio) - 0.35
    )
    purchases = ((clicks == 1) & (rng.random(n_rows) < p_buy_given_click)).astype(np.int64)
    revenue_usd = purchases * prices_usd

    # Graded relevance labels (0=no click, 1=click, 3=purchase)
    relevance_labels = np.where(purchases == 1, 3.0, np.where(clicks == 1, 1.0, 0.0))

    # Combined neural feature matrix:
    # [tabular (8) | session (4) | query_emb (D) | listing_emb (D) | emb_interaction (D) | semantic_sim (1) | multimodal (M) | mm_interaction (M) | multimodal_sim (1)]
    emb_interaction = query_embeddings * listing_embeddings
    mm_interaction = q_visual_rep * multimodal_embeddings
    all_neural_features = np.hstack(
        [
            tabular_features,
            session_features,
            query_embeddings,
            listing_embeddings,
            emb_interaction,
            semantic_sim[:, None],
            multimodal_embeddings,
            mm_interaction,
            multimodal_sim[:, None],
        ]
    )

    df = pd.DataFrame(
        {
            "query_id": query_ids,
            "query_segment": query_segments,
            "seasonality_window": seasonality_windows,
            "logged_position": logged_positions,
            "is_random_slice": is_random_slice,
            "click": clicks,
            "purchase": purchases,
            "relevance_label": relevance_labels,
            "true_utility": true_utility,
            "revenue_usd": revenue_usd,
        }
    )
    for idx, col in enumerate(TABULAR_FEATURE_NAMES):
        df[col] = tabular_features[:, idx]
    for idx, col in enumerate(SESSION_FEATURE_NAMES):
        df[col] = session_features[:, idx]

    return RankingDataset(
        df=df,
        tabular_features=tabular_features,
        session_features=session_features,
        query_embeddings=query_embeddings,
        listing_embeddings=listing_embeddings,
        multimodal_embeddings=multimodal_embeddings,
        all_neural_features=all_neural_features,
        query_ids=query_ids,
        query_segments=query_segments,
        logged_positions=logged_positions,
        is_random_slice=is_random_slice,
        clicks=clicks,
        purchases=purchases,
        relevance_labels=relevance_labels,
        true_utility=true_utility,
        prices_usd=prices_usd,
        revenue_usd=revenue_usd,
        seasonality_windows=seasonality_windows,
    )


def generate_etsy_dataset(
    config: DataConfig, seed: int = 42
) -> Dict[str, RankingDataset]:
    """Generate train, validation, and frozen holdout test splits."""
    rng = np.random.default_rng(seed)
    train = _generate_split(
        rng=rng,
        n_queries=config.n_queries_train,
        candidates_per_query=config.candidates_per_query,
        embedding_dim=config.embedding_dim,
        multimodal_dim=config.multimodal_dim,
        random_exploration_fraction=config.random_exploration_fraction,
        position_bias_eta=config.position_bias_eta,
        query_id_offset=0,
    )
    val = _generate_split(
        rng=rng,
        n_queries=config.n_queries_val,
        candidates_per_query=config.candidates_per_query,
        embedding_dim=config.embedding_dim,
        multimodal_dim=config.multimodal_dim,
        random_exploration_fraction=config.random_exploration_fraction,
        position_bias_eta=config.position_bias_eta,
        query_id_offset=config.n_queries_train,
    )
    test = _generate_split(
        rng=rng,
        n_queries=config.n_queries_test,
        candidates_per_query=config.candidates_per_query,
        embedding_dim=config.embedding_dim,
        multimodal_dim=config.multimodal_dim,
        random_exploration_fraction=0.0,  # Frozen holdout ranked evaluation
        position_bias_eta=config.position_bias_eta,
        query_id_offset=config.n_queries_train + config.n_queries_val,
    )
    return {"train": train, "val": val, "test": test}
