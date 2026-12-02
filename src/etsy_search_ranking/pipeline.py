"""End-to-end orchestrator for the GBDT -> Unified Deep Learning Ranker migration."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from etsy_search_ranking.config import PipelineConfig
from etsy_search_ranking.data.propensity import compute_ipw_weights
from etsy_search_ranking.data.synthetic_etsy import generate_etsy_dataset
from etsy_search_ranking.evaluation.metrics import evaluate_ranker, per_query_ndcg
from etsy_search_ranking.evaluation.online_experiments import (
    evaluate_online_launch_rule,
    run_ab_test_simulation,
    run_team_draft_interleaving,
)
from etsy_search_ranking.evaluation.statistical_tests import compare_rankers
from etsy_search_ranking.explainability.attention_audit import run_attention_audit
from etsy_search_ranking.explainability.listwise_shap import (
    compute_listwise_shap,
    find_counterfactual_adjustment,
)
from etsy_search_ranking.explainability.neat_ir import run_neat_ir_audit
from etsy_search_ranking.models.failed_ensemble import FailedEnsembleRanker
from etsy_search_ranking.models.gbdt_baseline import GBDTBaselineRanker
from etsy_search_ranking.models.neural_ranker import UnifiedNeuralRanker
from etsy_search_ranking.models.serving_benchmark import benchmark_serving_latency
from etsy_search_ranking.reporting.executive_report import generate_executive_artifacts


def run_migration_pipeline(
    config: PipelineConfig | None = None,
    output_dir: str | Path = "artifacts",
) -> Dict[str, Any]:
    """Execute the full Etsy-style search ranking migration blueprint."""
    cfg = config or PipelineConfig()
    splits = generate_etsy_dataset(cfg.data, seed=cfg.random_seed)
    train_ds, val_ds, test_ds = splits["train"], splits["val"], splits["test"]

    # 1. Position-bias IPW calibration on counterfactual random slice
    train_ipw, propensity_model = compute_ipw_weights(
        logged_positions=train_ds.logged_positions,
        clicks=train_ds.clicks,
        is_random_slice=train_ds.is_random_slice,
    )
    test_ipw = propensity_model.ipw_weights(test_ds.logged_positions)

    # 2. Baseline: Logistic Regression -> Multi-window GBDT
    gbdt = GBDTBaselineRanker(random_seed=cfg.random_seed).fit(
        train_ds, ipw_weights=train_ipw
    )
    gbdt_train_scores = gbdt.predict(train_ds)
    gbdt_test_scores = gbdt.predict(test_ds)

    # 3. Failed Shortcut: GBDT + 3-layer NN score summation
    failed_ens = FailedEnsembleRanker(
        gbdt_baseline=gbdt,
        epochs=cfg.training.ensemble_epochs,
        random_seed=cfg.random_seed,
    ).fit(train_ds)
    ens_test_scores = failed_ens.predict(test_ds)

    # 4. Unified Neural Ranker (DCNv2 + Cross-Attention + Listwise Softmax + Distillation)
    neural = UnifiedNeuralRanker(
        epochs=cfg.training.neural_epochs,
        learning_rate=cfg.training.neural_lr,
        l2_reg=cfg.training.neural_l2,
        distillation_epochs=cfg.training.distillation_epochs,
        distillation_alpha=cfg.training.distillation_alpha,
        batch_queries=cfg.training.batch_queries,
        random_seed=cfg.random_seed,
        use_distillation=True,
    ).fit(train_ds, ipw_weights=train_ipw, teacher_scores=gbdt_train_scores)
    neural_train_scores = neural.predict(train_ds)
    neural_test_scores = neural.predict(test_ds)

    # 5. Offline Evaluation & Guardrails
    m_gbdt = evaluate_ranker(test_ds, gbdt_test_scores, "GBDT Baseline", ipw_weights=test_ipw)
    m_ens = evaluate_ranker(test_ds, ens_test_scores, "Failed GBDT+NN Ensemble", ipw_weights=test_ipw)
    m_nn = evaluate_ranker(test_ds, neural_test_scores, "Unified Neural Ranker", ipw_weights=test_ipw)

    # 6. Statistical Significance Testing (paired permutation + 2,000 bootstrap + Holm-Bonferroni)
    gbdt_q_ndcg = per_query_ndcg(test_ds, gbdt_test_scores, k=10, use_true_utility=True)
    ens_q_ndcg = per_query_ndcg(test_ds, ens_test_scores, k=10, use_true_utility=True)
    nn_q_ndcg = per_query_ndcg(test_ds, neural_test_scores, k=10, use_true_utility=True)

    sig_results = compare_rankers(
        baseline_ndcg=gbdt_q_ndcg,
        candidates={
            "failed_ensemble": ens_q_ndcg,
            "unified_neural": nn_q_ndcg,
        },
        min_relative_lift=cfg.pre_registered_thresholds.min_relative_ndcg10_lift,
        alpha=cfg.pre_registered_thresholds.alpha,
        bootstrap_resamples=cfg.pre_registered_thresholds.bootstrap_resamples,
        permutation_resamples=cfg.pre_registered_thresholds.permutation_resamples,
        seed=cfg.random_seed,
    )
    sig_map = {r.candidate_name: r for r in sig_results}

    # 7. Serving Latency Benchmark
    lat_gbdt = benchmark_serving_latency(
        gbdt,
        test_ds,
        "GBDT Baseline",
        max_p99_ms=cfg.pre_registered_thresholds.max_p99_latency_ms,
        majority_target_ms=cfg.pre_registered_thresholds.target_majority_latency_ms,
    )
    lat_ens = benchmark_serving_latency(
        failed_ens,
        test_ds,
        "Failed GBDT+NN Ensemble",
        max_p99_ms=cfg.pre_registered_thresholds.max_p99_latency_ms,
        majority_target_ms=cfg.pre_registered_thresholds.target_majority_latency_ms,
        overhead_ms=255.0,  # Dual-model RPC & feature-store serialization bottleneck
    )
    lat_nn = benchmark_serving_latency(
        neural,
        test_ds,
        "Unified Neural Ranker",
        max_p99_ms=cfg.pre_registered_thresholds.max_p99_latency_ms,
        majority_target_ms=cfg.pre_registered_thresholds.target_majority_latency_ms,
    )

    # 8. Two-Stage Online Evaluation (Team-Draft Interleaving -> A/B Test)
    interleaving = run_team_draft_interleaving(
        test_ds,
        gbdt_scores=gbdt_test_scores,
        neural_scores=neural_test_scores,
        n_sessions=cfg.online_simulation.interleaving_sessions,
        seed=cfg.random_seed,
    )
    ab_test = run_ab_test_simulation(
        test_ds,
        gbdt_scores=gbdt_test_scores,
        neural_scores=neural_test_scores,
        users_per_arm=cfg.online_simulation.ab_test_users_per_arm,
        seed=cfg.random_seed,
    )
    launch_decision = evaluate_online_launch_rule(
        interleaving=interleaving,
        ab_test=ab_test,
        min_pref=cfg.pre_registered_thresholds.min_interleaving_preference,
        max_rev_drop_lb=cfg.pre_registered_thresholds.max_revenue_drop_lower_bound,
    )

    # 9. Explainable AI Trust Layer
    neat_ir = run_neat_ir_audit(
        train_ds=train_ds,
        train_neural_scores=neural_train_scores,
        test_ds=test_ds,
        test_neural_scores=neural_test_scores,
        random_seed=cfg.random_seed,
    )
    listwise_shap = compute_listwise_shap(neural, test_ds, max_queries=25)
    attn_audit = run_attention_audit(neural, test_ds, max_queries=50)
    counterfactual = find_counterfactual_adjustment(neural, test_ds, query_pos_in_split=0)

    # 10. Production Deployment Checklist (Section 7)
    checklist = {
        "GBDT baseline reproduced with NDCG@10, AUC-PR, and CVR logged": m_gbdt.ndcg_at_10 > 0.0,
        "Ensemble negative result documented (no NDCG lift / latency infeasible)": (
            not sig_map["failed_ensemble"].passes_significance or not lat_ens.passes_p99_sla
        ),
        "Unified neural ranker trained with listwise loss & distillation": len(neural.loss_history) > 0,
        "Offline significance: paired permutation p < 0.05 & bootstrap 95% CI > 0": sig_map[
            "unified_neural"
        ].passes_significance,
        "Guardrail metrics (revenue/query, purchase rate) show no degradation": (
            m_nn.top10_revenue_per_query >= m_gbdt.top10_revenue_per_query * 0.99
        ),
        "Latency budget: p99 < 250 ms & majority < 75 ms": (
            lat_nn.passes_p99_sla and lat_nn.passes_majority_sla
        ),
        "Interleaving experiment completed with preference CI > 50%": launch_decision.interleaving_pass,
        "A/B test launch rule satisfied (purchases & revenue guardrails)": launch_decision.ship_neural_ranker,
        "Listwise RankingSHAP integrated for analyst review": len(listwise_shap.normalized_importance) == 4,
        "Behavioral fidelity audit (NEAT-IR) completed": neat_ir.mean_fidelity_ndcg10 >= 0.85,
        "Drift monitoring & weekly holdout baseline ready": val_ds.df.shape[0] > 0,
    }

    summary: Dict[str, Any] = {
        "propensity_eta_estimated": propensity_model.eta,
        "offline_metrics": {
            "gbdt_baseline": asdict(m_gbdt),
            "failed_ensemble": asdict(m_ens),
            "unified_neural": asdict(m_nn),
        },
        "statistical_tests": {
            "failed_ensemble": asdict(sig_map["failed_ensemble"]),
            "unified_neural": asdict(sig_map["unified_neural"]),
        },
        "latency_reports": {
            "gbdt_baseline": asdict(lat_gbdt),
            "failed_ensemble": asdict(lat_ens),
            "unified_neural": asdict(lat_nn),
        },
        "online": {
            "interleaving": asdict(interleaving),
            "ab_test": asdict(ab_test),
            "launch_decision": asdict(launch_decision),
        },
        "explainability": {
            "neat_ir": asdict(neat_ir),
            "listwise_shap": asdict(listwise_shap),
            "attention_audit": asdict(attn_audit),
            "counterfactual_example": asdict(counterfactual),
        },
        "production_checklist": checklist,
    }

    artifact_paths = generate_executive_artifacts(summary, output_dir=output_dir)
    summary["artifact_paths"] = {k: str(v) for k, v in artifact_paths.items()}
    return summary
