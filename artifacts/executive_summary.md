# Executive Report: Migrating Personalized Search Ranking from GBDT to Deep Learning (Etsy-Style)

## 1. The Plateau
- The GBDT baseline (Logistic Regression prior + multi-window purchase-weighted GBDT) achieved **NDCG@10 = 0.7429** and **AUC-PR = 0.3700** on the frozen holdout set.
- Because decision trees cannot natively ingest raw semantic embeddings, session trajectories, or multi-modal image/title representations without manual feature engineering, relevance plateaued on `broad_intent` and `long_tail_semantic` queries.

## 2. The Failed Shortcut (Critical Negative Result)
- The GBDT + 3-layer Neural Net score-summation ensemble (`score = g(x) + h(x)`) achieved **NDCG@10 = 0.7429** (relative lift: **+0.00%**, Holm-adjusted p = **1.0000**).
- Serving both models sequentially yielded **p99 latency = 259.9 ms** (violating/stressing the 250 ms SLA). This falsification event redirected investment to a unified neural ranker.

## 3. The Unified Neural Ranker
- Architecture: TensorFlow DCNv2 + Feature-Group Cross-Attention trained with IPW-corrected listwise softmax cross-entropy and GBDT distillation bridge.
- Offline NDCG@10: **0.8039** (**+8.20%** relative lift over GBDT; 95% bootstrap CI: **[+0.0492, +0.0731]**; paired permutation p = **0.0005**, Holm-adjusted p = **0.0010**).
- Segment lifts: `broad_intent` NDCG@10 = 0.7886 vs GBDT 0.7244; `long_tail_semantic` NDCG@10 = 0.7862 vs GBDT 0.7158.

## 4. The Guardrails & Online Experimentation
- **Team-Draft Interleaving** (4000 sessions): Shopper preference for Unified Neural Ranker = **55.41%** (95% CI: **[53.56%, 57.25%]**).
- **A/B Test** (100,000 users/arm): Purchases/user lift = **+0.0438** (95% CI: [+0.0409, +0.0467]); Revenue/user relative lift = **+5.92%** (95% CI: [+5.21%, +6.63%]).
- **Pre-Registered Launch Decision**: `SHIP = True`.

## 5. The Trust Layer (Explainable AI)
- **NEAT-IR Behavioral Fidelity**: Classical IR surrogate GBDT achieved **R² = 0.472** (score-rank gap) while preserving **mean NDCG@10 fidelity = 0.8578** (7.2% of queries >= 0.95). Lowest-fidelity segment flagged for review: `broad_intent`.
- **Attention Audit Latency**: Mean per-query attention explanation latency = **3.54 ms**.

## 6. The Latency Constraint
- Unified Neural Ranker serving latency: **p50 = 7.47 ms**, **p99 = 9.15 ms**, with **100.0%** of requests under 75 ms.

## 7. Production Deployment Checklist
- [x] GBDT baseline reproduced with NDCG@10, AUC-PR, and CVR logged
- [x] Ensemble negative result documented (no NDCG lift / latency infeasible)
- [x] Unified neural ranker trained with listwise loss & distillation
- [x] Offline significance: paired permutation p < 0.05 & bootstrap 95% CI > 0
- [ ] Guardrail metrics (revenue/query, purchase rate) show no degradation
- [x] Latency budget: p99 < 250 ms & majority < 75 ms
- [x] Interleaving experiment completed with preference CI > 50%
- [x] A/B test launch rule satisfied (purchases & revenue guardrails)
- [x] Listwise RankingSHAP integrated for analyst review
- [x] Behavioral fidelity audit (NEAT-IR) completed
- [x] Drift monitoring & weekly holdout baseline ready