"""Interactive Streamlit Dashboard for Stakeholder Review (Section 6).

Run with:
    streamlit run src/etsy_search_ranking/reporting/dashboard_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go


def main() -> None:  # pragma: no cover
    import streamlit as st

    st.set_page_config(
        page_title="Etsy-Style Search Ranking Migration",
        layout="wide",
    )
    st.title("Personalized Search Ranking: GBDT -> Unified Deep Learning")

    results_path = Path("artifacts/migration_results.json")
    if not results_path.exists():
        st.warning(
            "No artifacts found at `artifacts/migration_results.json`. "
            "Run `python scripts/run_full_migration.py` first."
        )
        return

    data = json.loads(results_path.read_text(encoding="utf-8"))
    nn_sig = data["statistical_tests"]["unified_neural"]
    inter = data["online"]["interleaving"]
    lat_nn = data["latency_reports"]["unified_neural"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unified Neural NDCG@10", f"{nn_sig['candidate_mean_ndcg']:.4f}", f"{nn_sig['relative_lift']*100:+.2f}%")
    col2.metric("Permutation p-value", f"{nn_sig['holm_adjusted_p_value']:.4f}")
    col3.metric("Interleaving Preference", f"{inter['neural_preference_rate']*100:.1f}%")
    col4.metric("Serving p99 Latency", f"{lat_nn['p99_ms']:.1f} ms")

    st.subheader("Offline Model Comparison")
    metrics = list(data["offline_metrics"].values())
    fig = go.Figure(
        data=[
            go.Bar(
                name="NDCG@10",
                x=[m["model_name"] for m in metrics],
                y=[m["ndcg_at_10"] for m in metrics],
            ),
            go.Bar(
                name="NDCG@5",
                x=[m["model_name"] for m in metrics],
                y=[m["ndcg_at_5"] for m in metrics],
            ),
        ]
    )
    fig.update_layout(barmode="group", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Listwise RankingSHAP Feature-Group Importance")
    shap_imp = data["explainability"]["listwise_shap"]["normalized_importance"]
    fig_shap = go.Figure(
        data=[
            go.Bar(
                x=[v * 100.0 for v in shap_imp.values()],
                y=list(shap_imp.keys()),
                orientation="h",
            )
        ]
    )
    fig_shap.update_layout(xaxis_title="Importance (%)", template="plotly_white")
    st.plotly_chart(fig_shap, use_container_width=True)

    st.subheader("Production Deployment Checklist")
    for item, ok in data["production_checklist"].items():
        st.checkbox(item, value=ok, disabled=True)


if __name__ == "__main__":  # pragma: no cover
    main()
