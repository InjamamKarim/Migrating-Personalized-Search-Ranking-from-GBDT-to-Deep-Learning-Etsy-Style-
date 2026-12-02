"""CLI entrypoint to run the full GBDT -> Unified Neural Ranker migration."""

from __future__ import annotations

import argparse
from pathlib import Path

from etsy_search_ranking.config import PipelineConfig
from etsy_search_ranking.pipeline import run_migration_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Etsy-Style Search Ranking Migration (GBDT -> Deep Learning)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.json",
        help="Path to pipeline JSON config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory to write reports, metrics JSON, and Plotly HTML charts.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    config = PipelineConfig.from_json(cfg_path) if cfg_path.exists() else PipelineConfig()
    summary = run_migration_pipeline(config=config, output_dir=args.output_dir)

    nn_sig = summary["statistical_tests"]["unified_neural"]
    ens_sig = summary["statistical_tests"]["failed_ensemble"]
    inter = summary["online"]["interleaving"]
    launch = summary["online"]["launch_decision"]
    lat_nn = summary["latency_reports"]["unified_neural"]

    print("=== Etsy-Style Search Ranking Migration Summary ===")
    print(f"Estimated Position-Bias Eta (IPW): {summary['propensity_eta_estimated']:.3f}")
    print(
        f"GBDT Baseline NDCG@10:   {summary['offline_metrics']['gbdt_baseline']['ndcg_at_10']:.4f}"
    )
    print(
        f"Failed Ensemble NDCG@10: {ens_sig['candidate_mean_ndcg']:.4f} "
        f"({ens_sig['relative_lift']*100:+.2f}%, Holm p={ens_sig['holm_adjusted_p_value']:.4f})"
    )
    print(
        f"Unified Neural NDCG@10:  {nn_sig['candidate_mean_ndcg']:.4f} "
        f"({nn_sig['relative_lift']*100:+.2f}%, 95% CI=[{nn_sig['ci_95_low']:+.4f}, {nn_sig['ci_95_high']:+.4f}], "
        f"Holm p={nn_sig['holm_adjusted_p_value']:.4f})"
    )
    print(
        f"Interleaving Preference: {inter['neural_preference_rate']*100:.2f}% "
        f"(95% CI=[{inter['ci_95_low']*100:.2f}%, {inter['ci_95_high']*100:.2f}%])"
    )
    print(
        f"Unified Neural Latency:  p50={lat_nn['p50_ms']:.2f} ms, p99={lat_nn['p99_ms']:.2f} ms, "
        f"<75ms={lat_nn['pct_under_75ms']*100:.1f}%"
    )
    print(f"Pre-Registered Ship Gate: {launch['ship_neural_ranker']}")
    print(f"Executive Report:        {summary['artifact_paths']['markdown']}")


if __name__ == "__main__":
    main()
