"""Configuration dataclasses and pre-registered evaluation thresholds."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class DataConfig:
    """Parameters governing Etsy-style synthetic search log generation."""

    n_queries_train: int = 600
    n_queries_val: int = 150
    n_queries_test: int = 250
    candidates_per_query: int = 25
    embedding_dim: int = 16
    multimodal_dim: int = 16
    random_exploration_fraction: float = 0.05
    position_bias_eta: float = 1.15


@dataclass(frozen=True)
class TrainingConfig:
    """Model training hyperparameters."""

    neural_epochs: int = 35
    neural_lr: float = 0.02
    neural_l2: float = 0.0005
    distillation_alpha: float = 0.3
    distillation_epochs: int = 15
    ensemble_epochs: int = 20
    batch_queries: int = 32


@dataclass(frozen=True)
class PreRegisteredThresholds:
    """Pre-registered launch & statistical significance gates (Section 4 & 7)."""

    min_relative_ndcg10_lift: float = 0.01
    alpha: float = 0.05
    bootstrap_resamples: int = 2000
    permutation_resamples: int = 2000
    max_p99_latency_ms: float = 250.0
    target_majority_latency_ms: float = 75.0
    min_interleaving_preference: float = 0.50
    max_revenue_drop_lower_bound: float = -0.01
    min_behavioral_fidelity_ndcg10: float = 0.95
    min_behavioral_fidelity_query_pct: float = 0.90


@dataclass(frozen=True)
class OnlineSimulationConfig:
    """Parameters for two-stage online evaluation (Interleaving -> A/B test)."""

    interleaving_sessions: int = 4000
    ab_test_users_per_arm: int = 100000


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration for the GBDT -> Neural Ranker migration pipeline."""

    random_seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    pre_registered_thresholds: PreRegisteredThresholds = field(
        default_factory=PreRegisteredThresholds
    )
    online_simulation: OnlineSimulationConfig = field(
        default_factory=OnlineSimulationConfig
    )

    @classmethod
    def from_json(cls, path: str | Path) -> "PipelineConfig":
        """Load configuration from a JSON file."""
        raw: Dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            random_seed=raw.get("random_seed", 42),
            data=DataConfig(**raw.get("data", {})),
            training=TrainingConfig(**raw.get("training", {})),
            pre_registered_thresholds=PreRegisteredThresholds(
                **raw.get("pre_registered_thresholds", {})
            ),
            online_simulation=OnlineSimulationConfig(**raw.get("online_simulation", {})),
        )
