"""End-to-end smoke test for the full GBDT -> Unified Neural Ranker migration pipeline."""

import tempfile
import unittest
from pathlib import Path

from etsy_search_ranking.config import DataConfig, OnlineSimulationConfig, PipelineConfig, TrainingConfig
from etsy_search_ranking.pipeline import run_migration_pipeline


class TestPipelineE2E(unittest.TestCase):
    def test_full_pipeline_runs_and_writes_artifacts(self) -> None:
        cfg = PipelineConfig(
            random_seed=42,
            data=DataConfig(
                n_queries_train=150,
                n_queries_val=40,
                n_queries_test=60,
                candidates_per_query=15,
            ),
            training=TrainingConfig(
                neural_epochs=12,
                distillation_epochs=5,
                ensemble_epochs=6,
                batch_queries=16,
            ),
            online_simulation=OnlineSimulationConfig(
                interleaving_sessions=500,
                ab_test_users_per_arm=25000,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = run_migration_pipeline(config=cfg, output_dir=tmpdir)
            self.assertIn("unified_neural", summary["offline_metrics"])
            self.assertIn("failed_ensemble", summary["statistical_tests"])
            self.assertTrue(Path(summary["artifact_paths"]["markdown"]).exists())
            self.assertTrue(Path(summary["artifact_paths"]["json"]).exists())
            self.assertTrue(Path(summary["artifact_paths"]["ndcg_plot"]).exists())


if __name__ == "__main__":
    unittest.main()
