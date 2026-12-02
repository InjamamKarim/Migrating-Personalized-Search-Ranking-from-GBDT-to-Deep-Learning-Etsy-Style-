"""GBDT Baseline Ranker: Logistic Regression -> GBDT with purchase-weighted NDCG optimization (Section 3.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from etsy_search_ranking.data.synthetic_etsy import RankingDataset


@dataclass
class GBDTBaselineRanker:
    """Etsy-style GBDT baseline: LR prior feeding into multi-window GBDT."""

    random_seed: int = 42
    max_iter: int = 160
    max_depth: int = 5
    learning_rate: float = 0.06
    scaler: StandardScaler = field(default_factory=StandardScaler)
    lr_model: LogisticRegression = field(
        default_factory=lambda: LogisticRegression(max_iter=500, C=1.0)
    )
    window_models: Dict[int, HistGradientBoostingRegressor] = field(default_factory=dict)
    global_model: Optional[HistGradientBoostingRegressor] = None

    def _build_gbdt_matrix(
        self, dataset: RankingDataset, lr_probs: np.ndarray
    ) -> np.ndarray:
        return np.column_stack(
            [
                dataset.tabular_features,
                lr_probs,
                dataset.seasonality_windows.astype(np.float64),
            ]
        )

    def fit(
        self,
        dataset: RankingDataset,
        ipw_weights: Optional[np.ndarray] = None,
    ) -> "GBDTBaselineRanker":
        """Fit Logistic Regression prior and multi-window purchase-weighted GBDT."""
        X_tab = self.scaler.fit_transform(dataset.tabular_features)
        # Purchase-or-click binary target for LR prior (falls back to click if purchases sparse)
        y_lr = (dataset.relevance_labels >= 1.0).astype(np.int64)
        self.lr_model.fit(X_tab, y_lr, sample_weight=ipw_weights)
        lr_probs = self.lr_model.predict_proba(X_tab)[:, 1]

        X_gbdt = self._build_gbdt_matrix(dataset, lr_probs)

        # Purchase-weighted NDCG proxy target:
        # Emphasize purchases (3.0) over clicks (1.0) and weight by IPW
        y_target = dataset.relevance_labels.astype(np.float64)
        if ipw_weights is None:
            sample_weights = np.ones_like(y_target)
        else:
            sample_weights = ipw_weights.copy()

        # Train global GBDT across all windows + per-seasonality-window GBDTs
        self.global_model = HistGradientBoostingRegressor(
            max_iter=self.max_iter,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_seed,
            l2_regularization=1.0,
        )
        self.global_model.fit(X_gbdt, y_target, sample_weight=sample_weights)

        self.window_models = {}
        for win in sorted(np.unique(dataset.seasonality_windows).tolist()):
            mask = dataset.seasonality_windows == win
            if np.sum(mask) < 50:
                continue
            model = HistGradientBoostingRegressor(
                max_iter=max(80, self.max_iter // 2),
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_seed + int(win),
                l2_regularization=1.5,
            )
            model.fit(X_gbdt[mask], y_target[mask], sample_weight=sample_weights[mask])
            self.window_models[int(win)] = model

        return self

    def predict(self, dataset: RankingDataset) -> np.ndarray:
        """Predict ranking scores using global + seasonality-window GBDT ensemble."""
        if self.global_model is None:
            raise RuntimeError("GBDTBaselineRanker must be fitted before calling predict.")

        X_tab = self.scaler.transform(dataset.tabular_features)
        lr_probs = self.lr_model.predict_proba(X_tab)[:, 1]
        X_gbdt = self._build_gbdt_matrix(dataset, lr_probs)

        scores = self.global_model.predict(X_gbdt)
        for win, model in self.window_models.items():
            mask = dataset.seasonality_windows == win
            if np.any(mask):
                scores[mask] = 0.65 * scores[mask] + 0.35 * model.predict(X_gbdt[mask])
        return scores
