"""Unified Neural Ranker: DCNv2 + Feature-Group Attention + Listwise Loss + Optional GBDT Distillation (Sections 3.3 & 3.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from etsy_search_ranking.data.synthetic_etsy import RankingDataset

try:
    import tensorflow as tf

    _HAS_TF = True
except ImportError:  # pragma: no cover
    tf = None
    _HAS_TF = False


FEATURE_GROUP_NAMES: List[str] = [
    "tabular",
    "session",
    "semantic_embedding",
    "multimodal",
]


def _build_tf_dcnv2_model(
    input_dim: int,
    group_slices: List[Tuple[int, int]],
    l2_reg: float = 5e-4,
    seed: int = 42,
):
    """Build a TensorFlow Keras DCNv2 + Feature-Group Attention Ranker."""
    tf.keras.utils.set_random_seed(seed)
    reg = tf.keras.regularizers.l2(l2_reg)

    inp = tf.keras.Input(shape=(input_dim,), name="unified_features")

    # 1. Low-Rank Cross Network (DCNv2, 2 cross layers for explicit feature interactions)
    x0 = inp
    x_cross = x0
    cross_rank = min(16, input_dim)
    for i in range(2):
        u_proj = tf.keras.layers.Dense(
            cross_rank, use_bias=False, kernel_regularizer=reg, name=f"dcn_u_{i}"
        )(x_cross)
        v_proj = tf.keras.layers.Dense(
            input_dim, kernel_regularizer=reg, name=f"dcn_v_{i}"
        )(u_proj)
        x_cross = x0 * v_proj + x_cross

    # 2. Deep Tower (implicit nonlinear interactions)
    x_deep = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg, name="deep_1")(inp)
    x_deep = tf.keras.layers.Dropout(0.1)(x_deep)
    x_deep = tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=reg, name="deep_2")(x_deep)

    # 3. Feature-Group Attention (4 semantic groups -> interpretable attention weights)
    group_tokens = []
    for g_idx, (start, end) in enumerate(group_slices):
        slice_layer = tf.keras.layers.Lambda(
            lambda t, s=start, e=end: t[:, s:e],
            name=f"slice_{FEATURE_GROUP_NAMES[g_idx]}",
        )(inp)
        proj = tf.keras.layers.Dense(
            16, activation="tanh", kernel_regularizer=reg, name=f"proj_{FEATURE_GROUP_NAMES[g_idx]}"
        )(slice_layer)
        group_tokens.append(proj)

    # Stack (B, 4, 16)
    tokens = tf.keras.layers.Lambda(
        lambda lst: tf.stack(lst, axis=1), name="stack_tokens"
    )(group_tokens)
    attn_logits = tf.keras.layers.Dense(1, name="attn_logits")(tokens)  # (B, 4, 1)
    attn_weights = tf.keras.layers.Softmax(axis=1, name="attn_weights")(attn_logits)
    attn_pooled = tf.keras.layers.Lambda(
        lambda args: tf.reduce_sum(args[0] * args[1], axis=1),
        name="attn_pool",
    )([tokens, attn_weights])

    concat = tf.keras.layers.Concatenate(name="fusion")([x_cross, x_deep, attn_pooled])
    concat = tf.keras.layers.LayerNormalization(name="fusion_norm")(concat)
    hidden = tf.keras.layers.Dense(48, activation="relu", kernel_regularizer=reg, name="head_hidden")(concat)
    deep_score = tf.keras.layers.Dense(1, name="deep_score")(hidden)
    wide_score = tf.keras.layers.Dense(1, kernel_regularizer=reg, name="wide_linear")(inp)
    score = tf.keras.layers.Add(name="ranking_score")([wide_score, deep_score])

    ranker_model = tf.keras.Model(inputs=inp, outputs=score, name="UnifiedDCNv2Ranker")
    attn_model = tf.keras.Model(inputs=inp, outputs=tf.squeeze(attn_weights, axis=-1), name="AttentionExtractor")
    return ranker_model, attn_model


@dataclass
class UnifiedNeuralRanker:
    """Unified Deep Learning Ranker (TF Ranking-style listwise softmax + DCNv2 + Attention)."""

    epochs: int = 35
    learning_rate: float = 0.02
    l2_reg: float = 5e-4
    distillation_epochs: int = 15
    distillation_alpha: float = 0.3
    batch_queries: int = 32
    random_seed: int = 42
    use_distillation: bool = True

    scaler: StandardScaler = field(default_factory=StandardScaler)
    group_slices: List[Tuple[int, int]] = field(default_factory=list)
    loss_history: List[float] = field(default_factory=list)
    distill_loss_history: List[float] = field(default_factory=list)
    _tf_model: object = field(default=None, repr=False)
    _attn_model: object = field(default=None, repr=False)

    def _compute_group_slices(self, dataset: RankingDataset) -> List[Tuple[int, int]]:
        t_dim = dataset.tabular_features.shape[1]
        s_dim = dataset.session_features.shape[1]
        e_dim = (
            dataset.query_embeddings.shape[1]
            + dataset.listing_embeddings.shape[1]
            + dataset.query_embeddings.shape[1]
            + 1
        )
        m_dim = dataset.all_neural_features.shape[1] - (t_dim + s_dim + e_dim)
        return [
            (0, t_dim),
            (t_dim, t_dim + s_dim),
            (t_dim + s_dim, t_dim + s_dim + e_dim),
            (t_dim + s_dim + e_dim, t_dim + s_dim + e_dim + m_dim),
        ]

    @staticmethod
    def _pack_query_batches(
        X: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        groups: List[Tuple[int, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pack variable/fixed query lists into (N_queries, K_max, D) tensors."""
        n_q = len(groups)
        k_max = max(len(idx) for _, idx in groups)
        dim = X.shape[1]

        X_q = np.zeros((n_q, k_max, dim), dtype=np.float32)
        y_q = np.zeros((n_q, k_max), dtype=np.float32)
        w_q = np.zeros((n_q, k_max), dtype=np.float32)
        mask_q = np.zeros((n_q, k_max), dtype=np.float32)

        for q_i, (_, idx) in enumerate(groups):
            k = len(idx)
            X_q[q_i, :k] = X[idx]
            y_q[q_i, :k] = y[idx]
            w_q[q_i, :k] = weights[idx]
            mask_q[q_i, :k] = 1.0
        return X_q, y_q, w_q * mask_q

    def fit(
        self,
        dataset: RankingDataset,
        ipw_weights: Optional[np.ndarray] = None,
        teacher_scores: Optional[np.ndarray] = None,
    ) -> "UnifiedNeuralRanker":
        """Train unified neural ranker (with optional GBDT distillation bridge) using listwise softmax loss."""
        if not _HAS_TF:  # pragma: no cover
            raise ImportError("TensorFlow is required for UnifiedNeuralRanker.")

        X_scaled = self.scaler.fit_transform(dataset.all_neural_features).astype(np.float32)
        self.group_slices = self._compute_group_slices(dataset)
        self._tf_model, self._attn_model = _build_tf_dcnv2_model(
            input_dim=X_scaled.shape[1],
            group_slices=self.group_slices,
            l2_reg=self.l2_reg,
            seed=self.random_seed,
        )

        groups = dataset.iter_query_groups()
        y_raw = dataset.relevance_labels.astype(np.float32)
        w_raw = (
            np.ones_like(y_raw) if ipw_weights is None else ipw_weights.astype(np.float32)
        )

        X_q, y_q, w_q = self._pack_query_batches(X_scaled, y_raw, w_raw, groups)
        n_q, k_max, dim = X_q.shape

        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=self.learning_rate)

        # Optional Stage A: GBDT Teacher Distillation Bridge (Section 3.4)
        self.distill_loss_history = []
        if self.use_distillation and teacher_scores is not None:
            t_scores = teacher_scores.astype(np.float32)
            T_q, _, _ = self._pack_query_batches(
                t_scores[:, None], y_raw, w_raw, groups
            )
            T_q = T_q[:, :, 0]
            ds_distill = (
                tf.data.Dataset.from_tensor_slices((X_q, T_q))
                .shuffle(n_q, seed=self.random_seed)
                .batch(self.batch_queries)
            )
            for _ in range(self.distillation_epochs):
                ep_loss = 0.0
                steps = 0
                for xb, tb in ds_distill:
                    b_sz = tf.shape(xb)[0]
                    xb_flat = tf.reshape(xb, (-1, dim))
                    with tf.GradientTape() as tape:
                        preds = tf.reshape(self._tf_model(xb_flat, training=True), (b_sz, k_max))
                        # Listwise KL distillation from GBDT teacher
                        p_teacher = tf.nn.softmax(tb, axis=-1)
                        loss = tf.reduce_mean(
                            tf.nn.softmax_cross_entropy_with_logits(labels=p_teacher, logits=preds)
                        )
                    grads = tape.gradient(loss, self._tf_model.trainable_variables)
                    optimizer.apply_gradients(zip(grads, self._tf_model.trainable_variables))
                    ep_loss += float(loss.numpy())
                    steps += 1
                self.distill_loss_history.append(ep_loss / max(steps, 1))

        # Stage B: Fine-tune / train with IPW-weighted Listwise Softmax Cross-Entropy
        self.loss_history = []
        # Filter to queries with at least one positive click/purchase
        pos_mask = np.sum(y_q, axis=1) > 0.0
        X_pos = X_q[pos_mask]
        y_pos = y_q[pos_mask]
        w_pos = w_q[pos_mask]
        if self.use_distillation and teacher_scores is not None:
            t_pos = T_q[pos_mask]
            ds_train = (
                tf.data.Dataset.from_tensor_slices((X_pos, y_pos, w_pos, t_pos))
                .shuffle(len(X_pos), seed=self.random_seed)
                .batch(self.batch_queries)
            )
        else:
            ds_train = (
                tf.data.Dataset.from_tensor_slices((X_pos, y_pos, w_pos))
                .shuffle(len(X_pos), seed=self.random_seed)
                .batch(self.batch_queries)
            )

        for _ in range(self.epochs):
            ep_loss = 0.0
            steps = 0
            for batch in ds_train:
                if self.use_distillation and teacher_scores is not None:
                    xb, yb, wb, tb = batch
                else:
                    xb, yb, wb = batch
                    tb = None
                b_sz = tf.shape(xb)[0]
                xb_flat = tf.reshape(xb, (-1, dim))
                # Mildly clipped IPW-weighted relevance distribution per query
                wb_clipped = tf.clip_by_value(wb, 1.0, 2.5)
                y_weighted = yb * wb_clipped
                y_dist = y_weighted / (tf.reduce_sum(y_weighted, axis=-1, keepdims=True) + 1e-8)
                if tb is not None:
                    p_teacher = tf.nn.softmax(tb, axis=-1)
                    y_dist = (1.0 - self.distillation_alpha) * y_dist + self.distillation_alpha * p_teacher

                with tf.GradientTape() as tape:
                    logits = tf.reshape(self._tf_model(xb_flat, training=True), (b_sz, k_max))
                    ce_loss = tf.nn.softmax_cross_entropy_with_logits(
                        labels=y_dist, logits=logits
                    )
                    loss = tf.reduce_mean(ce_loss) + tf.add_n(self._tf_model.losses)
                grads = tape.gradient(loss, self._tf_model.trainable_variables)
                optimizer.apply_gradients(zip(grads, self._tf_model.trainable_variables))
                ep_loss += float(loss.numpy())
                steps += 1
            self.loss_history.append(ep_loss / max(steps, 1))

        return self

    def predict_raw(self, raw_neural_features: np.ndarray) -> np.ndarray:
        """Predict ranking scores directly from an unscaled feature matrix (used by SHAP/latency)."""
        if self._tf_model is None:
            raise RuntimeError("UnifiedNeuralRanker must be fitted before calling predict.")
        X_scaled = self.scaler.transform(raw_neural_features).astype(np.float32)
        preds = self._tf_model(X_scaled, training=False).numpy().ravel()
        return preds.astype(np.float64)

    def predict(self, dataset: RankingDataset) -> np.ndarray:
        """Predict ranking scores for a RankingDataset."""
        return self.predict_raw(dataset.all_neural_features)

    def predict_attention_weights(self, raw_neural_features: np.ndarray) -> Dict[str, np.ndarray]:
        """Return per-sample feature-group attention weights (Section 5.3)."""
        if self._attn_model is None:
            raise RuntimeError("UnifiedNeuralRanker must be fitted before extracting attention.")
        X_scaled = self.scaler.transform(raw_neural_features).astype(np.float32)
        attn = self._attn_model(X_scaled, training=False).numpy()
        return {name: attn[:, idx] for idx, name in enumerate(FEATURE_GROUP_NAMES)}
