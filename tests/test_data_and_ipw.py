"""Unit tests for synthetic Etsy dataset generation and IPW propensity estimation."""

import unittest
import numpy as np

from etsy_search_ranking.config import DataConfig
from etsy_search_ranking.data.propensity import compute_ipw_weights
from etsy_search_ranking.data.synthetic_etsy import generate_etsy_dataset


class TestDataAndIPW(unittest.TestCase):
    def test_dataset_shapes_and_feature_layers(self) -> None:
        cfg = DataConfig(n_queries_train=60, n_queries_val=20, n_queries_test=20, candidates_per_query=15)
        splits = generate_etsy_dataset(cfg, seed=123)
        train = splits["train"]

        self.assertEqual(len(train.df), 60 * 15)
        self.assertEqual(train.tabular_features.shape, (900, 8))
        self.assertEqual(train.session_features.shape, (900, 4))
        self.assertEqual(train.query_embeddings.shape, (900, cfg.embedding_dim))
        self.assertEqual(train.multimodal_embeddings.shape, (900, cfg.multimodal_dim))
        self.assertTrue(np.any(train.is_random_slice))

    def test_ipw_recovers_position_decay(self) -> None:
        cfg = DataConfig(
            n_queries_train=300,
            n_queries_val=20,
            n_queries_test=20,
            candidates_per_query=15,
            random_exploration_fraction=0.20,
            position_bias_eta=1.15,
        )
        splits = generate_etsy_dataset(cfg, seed=7)
        train = splits["train"]
        weights, prop_model = compute_ipw_weights(
            train.logged_positions, train.clicks, train.is_random_slice
        )
        self.assertGreater(prop_model.eta, 0.5)
        self.assertLess(prop_model.eta, 2.0)
        self.assertTrue(np.all(weights >= 1.0))
        self.assertTrue(np.all(weights <= prop_model.max_weight))


if __name__ == "__main__":
    unittest.main()
