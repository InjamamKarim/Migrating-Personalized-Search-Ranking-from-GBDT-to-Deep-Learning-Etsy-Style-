# Migrating Personalized Search Ranking from GBDT to Deep Learning (Etsy-Style)

A production-grade, measurement-first implementation of migrating a personalized search ranking layer from a **Gradient-Boosted Decision Tree (GBDT)** baseline to a **Unified Deep Learning Ranker** (TensorFlow DCNv2 + Feature-Group Cross-Attention + Listwise Softmax + GBDT Distillation), complete with position-bias correction, paired non-parametric statistical testing, two-stage online experimentation, explainable AI, latency benchmarking, and executive reporting.

## Architecture & Blueprint Mapping

| Blueprint Section | Module | Key Capabilities |
| :--- | :--- | :--- |
| **2. Data & Position Bias** | [`data/synthetic_etsy.py`](src/etsy_search_ranking/data/synthetic_etsy.py), [`data/propensity.py`](src/etsy_search_ranking/data/propensity.py) | 4 feature layers (engineered tabular, dense embeddings, session context, multimodal embeddings), counterfactual random-exploration slice, Inverse Propensity Scoring (IPW) |
| **3.1 GBDT Baseline** | [`models/gbdt_baseline.py`](src/etsy_search_ranking/models/gbdt_baseline.py) | Logistic Regression prior feeding multi-window purchase-weighted GBDT |
| **3.2 Failed Ensemble** | [`models/failed_ensemble.py`](src/etsy_search_ranking/models/failed_ensemble.py) | Negative result reproduction: `score(g, h, x) = g(x) + h(x)` showing offline non-improvement & serving latency infeasibility |
| **3.3–3.4 Unified Neural Ranker** | [`models/neural_ranker.py`](src/etsy_search_ranking/models/neural_ranker.py) | TensorFlow DCNv2 + Feature-Group Cross-Attention, IPW-weighted listwise softmax loss, GBDT-to-Neural distillation bridge |
| **4.1–4.2 Offline Eval & Stats** | [`evaluation/metrics.py`](src/etsy_search_ranking/evaluation/metrics.py), [`evaluation/statistical_tests.py`](src/etsy_search_ranking/evaluation/statistical_tests.py) | NDCG@10, NDCG@5, AUC-PR, revenue/CVR guardrails, 2,000-resample bootstrap CI, paired sign-flip permutation test, Holm-Bonferroni correction |
| **4.3 Online Experimentation** | [`evaluation/online_experiments.py`](src/etsy_search_ranking/evaluation/online_experiments.py) | Team-Draft Interleaving -> 100k/arm A/B test + Etsy pre-registered launch rule |
| **5. Explainable AI** | [`explainability/neat_ir.py`](src/etsy_search_ranking/explainability/neat_ir.py), [`explainability/listwise_shap.py`](src/etsy_search_ranking/explainability/listwise_shap.py), [`explainability/attention_audit.py`](src/etsy_search_ranking/explainability/attention_audit.py) | NEAT-IR behavioral fidelity & score-rank gap, Listwise RankingSHAP, attention latency audit, local counterfactuals |
| **6–7. Reporting & SLA** | [`reporting/executive_report.py`](src/etsy_search_ranking/reporting/executive_report.py), [`reporting/dashboard_app.py`](src/etsy_search_ranking/reporting/dashboard_app.py), [`models/serving_benchmark.py`](src/etsy_search_ranking/models/serving_benchmark.py) | Executive Markdown narrative, Plotly HTML charts, Streamlit dashboard, p50/p95/p99 latency SLA checks (<250 ms p99, majority <75 ms) |

## Quickstart

```bash
# Run the full migration pipeline and generate artifacts/
PYTHONPATH=src python scripts/run_full_migration.py

# Run the test suite
PYTHONPATH=src pytest -v

# Launch the interactive stakeholder dashboard (requires streamlit)
PYTHONPATH=src streamlit run src/etsy_search_ranking/reporting/dashboard_app.py
```

## Generated Artifacts

Running `scripts/run_full_migration.py` writes the following to `artifacts/`:
- `executive_summary.md` — 6-part executive narrative + 11-item Production Deployment Checklist
- `migration_results.json` — Complete structured metrics, CIs, p-values, and explainability outputs
- `model_comparison_ndcg.html` — Interactive Plotly comparison (GBDT vs Failed Ensemble vs Unified Neural)
- `interleaving_segment_preference.html` — Team-Draft Interleaving preference by query segment
- `listwise_shap_importance.html` — RankingSHAP feature-group attributions
- `latency_benchmark.html` — Serving p50 & p99 latency vs production SLA thresholds
