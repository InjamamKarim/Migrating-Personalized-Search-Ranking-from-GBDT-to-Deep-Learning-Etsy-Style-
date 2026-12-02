"""Generate executive-ready Markdown report, Plotly HTML figures, and Production Checklist."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import plotly.graph_objects as go


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _save_model_comparison_plot(metrics: List[Dict[str, Any]], out_dir: Path) -> Path:
    fig = go.Figure()
    names = [m["model_name"] for m in metrics]
    ndcg10 = [m["ndcg_at_10"] for m in metrics]
    ndcg5 = [m["ndcg_at_5"] for m in metrics]

    fig.add_trace(go.Bar(name="NDCG@10", x=names, y=ndcg10, marker_color="#1f77b4"))
    fig.add_trace(go.Bar(name="NDCG@5", x=names, y=ndcg5, marker_color="#ff7f0e"))
    fig.update_layout(
        title="Offline Relevance: GBDT Baseline vs Failed Ensemble vs Unified Neural Ranker",
        barmode="group",
        yaxis_title="Score",
        template="plotly_white",
    )
    path = out_dir / "model_comparison_ndcg.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def _save_interleaving_plot(interleaving: Dict[str, Any], out_dir: Path) -> Path:
    segs = list(interleaving["segment_preference"].keys())
    prefs = [interleaving["segment_preference"][s] * 100.0 for s in segs]

    fig = go.Figure(
        data=[
            go.Bar(
                x=segs,
                y=prefs,
                marker_color="#2ca02c",
                text=[f"{p:.1f}%" for p in prefs],
                textposition="auto",
            )
        ]
    )
    fig.add_hline(y=50.0, line_dash="dash", line_color="red", annotation_text="50% Parity")
    fig.update_layout(
        title="Team-Draft Interleaving: Shopper Preference for Unified Neural Ranker (%)",
        yaxis_title="Preference (%)",
        yaxis_range=[0, 100],
        template="plotly_white",
    )
    path = out_dir / "interleaving_segment_preference.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def _save_shap_plot(shap_report: Dict[str, Any], out_dir: Path) -> Path:
    groups = list(shap_report["normalized_importance"].keys())
    vals = [shap_report["normalized_importance"][g] * 100.0 for g in groups]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=groups,
                orientation="h",
                marker_color="#9467bd",
                text=[f"{v:.1f}%" for v in vals],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Listwise RankingSHAP: Feature-Group Contribution to Top-K Ordering (%)",
        xaxis_title="Normalized Shapley Importance (%)",
        template="plotly_white",
    )
    path = out_dir / "listwise_shap_importance.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def _save_latency_plot(latencies: List[Dict[str, Any]], out_dir: Path) -> Path:
    names = [l["model_name"] for l in latencies]
    p50 = [l["p50_ms"] for l in latencies]
    p99 = [l["p99_ms"] for l in latencies]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="p50 Latency (ms)", x=names, y=p50, marker_color="#17becf"))
    fig.add_trace(go.Bar(name="p99 Latency (ms)", x=names, y=p99, marker_color="#d62728"))
    fig.add_hline(y=250.0, line_dash="dash", line_color="red", annotation_text="250 ms p99 Budget")
    fig.add_hline(y=75.0, line_dash="dot", line_color="green", annotation_text="75 ms Majority Target")
    fig.update_layout(
        title="Serving Latency Benchmark (p50 & p99 ms)",
        barmode="group",
        yaxis_title="Latency (ms)",
        template="plotly_white",
    )
    path = out_dir / "latency_benchmark.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def generate_executive_artifacts(summary: Dict[str, Any], output_dir: str | Path) -> Dict[str, Path]:
    """Write JSON summary, Plotly HTML charts, and Executive Narrative Markdown."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "migration_results.json"
    json_path.write_text(
        json.dumps(summary, indent=2, default=_json_default), encoding="utf-8"
    )

    metrics_list = list(summary["offline_metrics"].values())
    lat_list = list(summary["latency_reports"].values())

    p_ndcg = _save_model_comparison_plot(metrics_list, out_dir)
    p_inter = _save_interleaving_plot(summary["online"]["interleaving"], out_dir)
    p_shap = _save_shap_plot(summary["explainability"]["listwise_shap"], out_dir)
    p_lat = _save_latency_plot(lat_list, out_dir)

    gbdt_m = summary["offline_metrics"]["gbdt_baseline"]
    ens_m = summary["offline_metrics"]["failed_ensemble"]
    nn_m = summary["offline_metrics"]["unified_neural"]
    sig_nn = summary["statistical_tests"]["unified_neural"]
    sig_ens = summary["statistical_tests"]["failed_ensemble"]
    inter = summary["online"]["interleaving"]
    ab = summary["online"]["ab_test"]
    launch = summary["online"]["launch_decision"]
    neat = summary["explainability"]["neat_ir"]
    attn = summary["explainability"]["attention_audit"]
    lat_nn = summary["latency_reports"]["unified_neural"]
    lat_ens = summary["latency_reports"]["failed_ensemble"]
    checklist = summary["production_checklist"]

    md_lines = [
        "# Executive Report: Migrating Personalized Search Ranking from GBDT to Deep Learning (Etsy-Style)",
        "",
        "## 1. The Plateau",
        f"- The GBDT baseline (Logistic Regression prior + multi-window purchase-weighted GBDT) achieved **NDCG@10 = {gbdt_m['ndcg_at_10']:.4f}** and **AUC-PR = {gbdt_m['auc_pr']:.4f}** on the frozen holdout set.",
        "- Because decision trees cannot natively ingest raw semantic embeddings, session trajectories, or multi-modal image/title representations without manual feature engineering, relevance plateaued on `broad_intent` and `long_tail_semantic` queries.",
        "",
        "## 2. The Failed Shortcut (Critical Negative Result)",
        f"- The GBDT + 3-layer Neural Net score-summation ensemble (`score = g(x) + h(x)`) achieved **NDCG@10 = {ens_m['ndcg_at_10']:.4f}** (relative lift: **{sig_ens['relative_lift']*100:+.2f}%**, Holm-adjusted p = **{sig_ens['holm_adjusted_p_value']:.4f}**).",
        f"- Serving both models sequentially yielded **p99 latency = {lat_ens['p99_ms']:.1f} ms** (violating/stressing the 250 ms SLA). This falsification event redirected investment to a unified neural ranker.",
        "",
        "## 3. The Unified Neural Ranker",
        f"- Architecture: TensorFlow DCNv2 + Feature-Group Cross-Attention trained with IPW-corrected listwise softmax cross-entropy and GBDT distillation bridge.",
        f"- Offline NDCG@10: **{nn_m['ndcg_at_10']:.4f}** (**{sig_nn['relative_lift']*100:+.2f}%** relative lift over GBDT; 95% bootstrap CI: **[{sig_nn['ci_95_low']:+.4f}, {sig_nn['ci_95_high']:+.4f}]**; paired permutation p = **{sig_nn['permutation_p_value']:.4f}**, Holm-adjusted p = **{sig_nn['holm_adjusted_p_value']:.4f}**).",
        f"- Segment lifts: `broad_intent` NDCG@10 = {nn_m['segment_ndcg_at_10']['broad_intent']:.4f} vs GBDT {gbdt_m['segment_ndcg_at_10']['broad_intent']:.4f}; `long_tail_semantic` NDCG@10 = {nn_m['segment_ndcg_at_10']['long_tail_semantic']:.4f} vs GBDT {gbdt_m['segment_ndcg_at_10']['long_tail_semantic']:.4f}.",
        "",
        "## 4. The Guardrails & Online Experimentation",
        f"- **Team-Draft Interleaving** ({inter['n_sessions']} sessions): Shopper preference for Unified Neural Ranker = **{inter['neural_preference_rate']*100:.2f}%** (95% CI: **[{inter['ci_95_low']*100:.2f}%, {inter['ci_95_high']*100:.2f}%]**).",
        f"- **A/B Test** ({ab['users_per_arm']:,} users/arm): Purchases/user lift = **{ab['purchases_lift_abs']:+.4f}** (95% CI: [{ab['purchases_lift_ci_95'][0]:+.4f}, {ab['purchases_lift_ci_95'][1]:+.4f}]); Revenue/user relative lift = **{ab['revenue_rel_lift']*100:+.2f}%** (95% CI: [{ab['revenue_rel_ci_95'][0]*100:+.2f}%, {ab['revenue_rel_ci_95'][1]*100:+.2f}%]).",
        f"- **Pre-Registered Launch Decision**: `SHIP = {launch['ship_neural_ranker']}`.",
        "",
        "## 5. The Trust Layer (Explainable AI)",
        f"- **NEAT-IR Behavioral Fidelity**: Classical IR surrogate GBDT achieved **R² = {neat['score_r2']:.3f}** (score-rank gap) while preserving **mean NDCG@10 fidelity = {neat['mean_fidelity_ndcg10']:.4f}** ({neat['pct_queries_ndcg10_ge_095']*100:.1f}% of queries >= 0.95). Lowest-fidelity segment flagged for review: `{neat['flagged_opaque_segment']}`.",
        f"- **Attention Audit Latency**: Mean per-query attention explanation latency = **{attn['mean_explanation_latency_ms']:.2f} ms**.",
        "",
        "## 6. The Latency Constraint",
        f"- Unified Neural Ranker serving latency: **p50 = {lat_nn['p50_ms']:.2f} ms**, **p99 = {lat_nn['p99_ms']:.2f} ms**, with **{lat_nn['pct_under_75ms']*100:.1f}%** of requests under 75 ms.",
        "",
        "## 7. Production Deployment Checklist",
    ]

    for item, passed in checklist.items():
        mark = "[x]" if passed else "[ ]"
        md_lines.append(f"- {mark} {item}")

    md_path = out_dir / "executive_summary.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "json": json_path,
        "markdown": md_path,
        "ndcg_plot": p_ndcg,
        "interleaving_plot": p_inter,
        "shap_plot": p_shap,
        "latency_plot": p_lat,
    }
