"""Failed GBDT + 3-Layer Neural Network Ensemble (Section 3.2 Negative Result).

Reproduces Etsy's first attempted migration:
    score(g, h, x) = g(x) + h(x),   loss = -ApproxNDCG(g(x) + h(x))
where g(x) is the frozen GBDT score and h(x) is a 3-layer MLP over tabular features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from sklearn.preprocessing import StandardScaler

from etsy_search_ranking.data.synthetic_etsy import RankingDataset
from etsy_search_ranking.models.gbdt_baseline import GBDTBaselineRanker


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -30.0, 30.0))
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


@dataclass
class FailedEnsembleRanker:
    """Reproduces the negative result: GBDT + 3-layer NN score summation."""

    gbdt_baseline: GBDTBaselineRanker
    epochs: int = 15
    lr: float = 0.001
    l2_reg: float = 0.50
    random_seed: int = 42
    scaler: StandardScaler = field(default_factory=StandardScaler)
    weights: List[np.ndarray] = field(default_factory=list)
    biases: List[np.ndarray] = field(default_factory=list)
    loss_history: List[float] = field(default_factory=list)

    def _init_mlp(self, in_dim: int) -> None:
        rng = np.random.default_rng(self.random_seed)
        dims = [in_dim, 32, 16, 1]
        self.weights = []
        self.biases = []
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i]) * 0.1
            self.weights.append(rng.normal(0.0, scale, size=(dims[i], dims[i + 1])))
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float64))

    def _forward_mlp(self, X: np.ndarray):
        a1 = _relu(X @ self.weights[0] + self.biases[0])
        a2 = _relu(a1 @ self.weights[1] + self.biases[1])
        out = (a2 @ self.weights[2] + self.biases[2]).ravel()
        return out, (X, a1, a2)

    def fit(self, dataset: RankingDataset) -> "FailedEnsembleRanker":
        """Train 3-layer residual NN h(x) on frozen GBDT scores g(x) with listwise loss."""
        g_scores = self.gbdt_baseline.predict(dataset)
        X_tab = self.scaler.fit_transform(dataset.tabular_features)
        self._init_mlp(X_tab.shape[1])
        self.loss_history = []

        groups = dataset.iter_query_groups()
        # Pre-pack query matrices assuming fixed or variable candidates
        for _epoch in range(self.epochs):
            epoch_loss = 0.0
            n_q = 0
            for _qid, idx in groups:
                y_q = dataset.relevance_labels[idx]
                if np.sum(y_q) <= 0.0:
                    continue
                X_q = X_tab[idx]
                g_q = g_scores[idx]
                h_q, (x0, a1, a2) = self._forward_mlp(X_q)
                combined = g_q + h_q

                # Listwise softmax cross-entropy proxy for -nDCG(g(x) + h(x))
                p_pred = _softmax_rows(combined[None, :])[0]
                y_dist = y_q / (np.sum(y_q) + 1e-12)
                loss = -np.sum(y_dist * np.log(np.clip(p_pred, 1e-12, 1.0)))
                epoch_loss += float(loss)
                n_q += 1

                # Gradient w.r.t. combined score -> h_q
                d_out = (p_pred - y_dist)[:, None]

                # Backprop through 3-layer MLP with strong L2 (reflecting limited signal)
                grad_w3 = a2.T @ d_out + self.l2_reg * self.weights[2]
                grad_b3 = np.sum(d_out, axis=0)
                d_a2 = (d_out @ self.weights[2].T) * (a2 > 0)

                grad_w2 = a1.T @ d_a2 + self.l2_reg * self.weights[1]
                grad_b2 = np.sum(d_a2, axis=0)
                d_a1 = (d_a2 @ self.weights[1].T) * (a1 > 0)

                grad_w1 = x0.T @ d_a1 + self.l2_reg * self.weights[0]
                grad_b1 = np.sum(d_a1, axis=0)

                for w, gw in zip(self.weights, [grad_w1, grad_w2, grad_w3]):
                    w -= self.lr * np.clip(gw, -1.0, 1.0)
                for b, gb in zip(self.biases, [grad_b1, grad_b2, grad_b3]):
                    b -= self.lr * np.clip(gb, -1.0, 1.0)

            self.loss_history.append(epoch_loss / max(n_q, 1))
        return self

    def predict(self, dataset: RankingDataset) -> np.ndarray:
        """Return g(x) + h(x) ensemble scores."""
        g_scores = self.gbdt_baseline.predict(dataset)
        X_tab = self.scaler.transform(dataset.tabular_features)
        h_scores, _ = self._forward_mlp(X_tab)
        return g_scores + h_scores
