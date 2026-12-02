"""Two-stage online experimentation: Team-Draft Interleaving -> A/B Test (Section 4.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from etsy_search_ranking.data.synthetic_etsy import RankingDataset


@dataclass(frozen=True)
class InterleavingResult:
    """Outcome of Team-Draft Interleaving between GBDT (A) and Neural Ranker (B)."""

    n_sessions: int
    total_attributed_clicks: int
    neural_wins: int
    gbdt_wins: int
    ties: int
    neural_preference_rate: float
    ci_95_low: float
    ci_95_high: float
    segment_preference: Dict[str, float]


@dataclass(frozen=True)
class ABTestResult:
    """Outcome of randomized A/B test sized for purchases & revenue per user."""

    users_per_arm: int
    gbdt_purchases_per_user: float
    neural_purchases_per_user: float
    purchases_lift_abs: float
    purchases_lift_ci_95: tuple[float, float]
    gbdt_revenue_per_user: float
    neural_revenue_per_user: float
    revenue_rel_lift: float
    revenue_rel_ci_95: tuple[float, float]


@dataclass(frozen=True)
class OnlineLaunchDecision:
    """Etsy pre-registered launch rule verification."""

    interleaving_pass: bool
    purchases_pass: bool
    revenue_guardrail_pass: bool
    ship_neural_ranker: bool


def run_team_draft_interleaving(
    dataset: RankingDataset,
    gbdt_scores: np.ndarray,
    neural_scores: np.ndarray,
    n_sessions: int = 4000,
    top_k: int = 10,
    seed: int = 42,
) -> InterleavingResult:
    """Simulate Team-Draft Interleaving by sampling queries and interleaving Ranker A vs B."""
    rng = np.random.default_rng(seed)
    groups = dataset.iter_query_groups()
    n_queries = len(groups)

    neural_wins = 0
    gbdt_wins = 0
    ties = 0
    total_clicks = 0
    seg_wins: Dict[str, list[int]] = {}

    for _ in range(n_sessions):
        q_idx = int(rng.integers(0, n_queries))
        _qid, idx = groups[q_idx]
        seg = str(dataset.query_segments[idx[0]])

        order_a = idx[np.argsort(-gbdt_scores[idx], kind="mergesort")]
        order_b = idx[np.argsort(-neural_scores[idx], kind="mergesort")]

        # Team-Draft Interleaving
        slate = []
        team = []
        used = set()
        ptr_a = 0
        ptr_b = 0
        first_a = bool(rng.random() < 0.5)

        while len(slate) < min(top_k, len(idx)):
            turns = ("A", "B") if first_a else ("B", "A")
            for t in turns:
                if len(slate) >= min(top_k, len(idx)):
                    break
                if t == "A":
                    while ptr_a < len(order_a) and int(order_a[ptr_a]) in used:
                        ptr_a += 1
                    if ptr_a < len(order_a):
                        item = int(order_a[ptr_a])
                        used.add(item)
                        slate.append(item)
                        team.append("A")
                else:
                    while ptr_b < len(order_b) and int(order_b[ptr_b]) in used:
                        ptr_b += 1
                    if ptr_b < len(order_b):
                        item = int(order_b[ptr_b])
                        used.add(item)
                        slate.append(item)
                        team.append("B")

        # Simulate shopper examination & clicks on the interleaved slate
        clicks_a = 0
        clicks_b = 0
        for pos, (item, owner) in enumerate(zip(slate, team), start=1):
            p_exam = pos ** -1.10
            u = dataset.true_utility[item]
            p_rel = 1.0 / (1.0 + np.exp(-np.clip(u - 0.35, -15.0, 15.0)))
            if rng.random() < p_exam * p_rel:
                total_clicks += 1
                if owner == "A":
                    clicks_a += 1
                else:
                    clicks_b += 1

        if clicks_b > clicks_a:
            neural_wins += 1
            seg_wins.setdefault(seg, []).append(1)
        elif clicks_a > clicks_b:
            gbdt_wins += 1
            seg_wins.setdefault(seg, []).append(0)
        else:
            ties += 1

    decided = neural_wins + gbdt_wins
    pref = neural_wins / max(decided, 1)
    se = np.sqrt(pref * (1.0 - pref) / max(decided, 1))
    ci_low = float(max(0.0, pref - 1.96 * se))
    ci_high = float(min(1.0, pref + 1.96 * se))

    seg_pref = {
        s: float(np.mean(vals)) if len(vals) > 0 else 0.5
        for s, vals in seg_wins.items()
    }

    return InterleavingResult(
        n_sessions=n_sessions,
        total_attributed_clicks=total_clicks,
        neural_wins=neural_wins,
        gbdt_wins=gbdt_wins,
        ties=ties,
        neural_preference_rate=float(pref),
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        segment_preference=seg_pref,
    )


def run_ab_test_simulation(
    dataset: RankingDataset,
    gbdt_scores: np.ndarray,
    neural_scores: np.ndarray,
    users_per_arm: int = 100000,
    seed: int = 42,
) -> ABTestResult:
    """Simulate a large-scale A/B test anchored on top-10 expected conversion & revenue."""
    rng = np.random.default_rng(seed)
    groups = dataset.iter_query_groups()

    def _arm_rates(scores: np.ndarray) -> tuple[float, float, float, float]:
        q_purch = []
        q_rev = []
        for _qid, idx in groups:
            top10 = idx[np.argsort(-scores[idx], kind="mergesort")[:10]]
            # Expected purchase probability & revenue per session
            p_click = 1.0 / (1.0 + np.exp(-np.clip(dataset.true_utility[top10] - 0.4, -15.0, 15.0)))
            pos_w = np.power(np.arange(1, len(top10) + 1, dtype=np.float64), -1.10)
            p_buy = 0.35 * p_click * pos_w
            exp_p = float(np.sum(p_buy))
            exp_r = float(np.sum(p_buy * dataset.prices_usd[top10]))
            q_purch.append(exp_p)
            q_rev.append(exp_r)
        return (
            float(np.mean(q_purch)),
            float(np.std(q_purch, ddof=1) + 0.25),
            float(np.mean(q_rev)),
            float(np.std(q_rev, ddof=1) + 12.0),
        )

    mu_p_a, sd_p_a, mu_r_a, sd_r_a = _arm_rates(gbdt_scores)
    mu_p_b, sd_p_b, mu_r_b, sd_r_b = _arm_rates(neural_scores)

    # Simulate user-level draws using normal-mean summary for 100k users/arm
    p_a = rng.normal(mu_p_a, sd_p_a / np.sqrt(users_per_arm))
    p_b = rng.normal(mu_p_b, sd_p_b / np.sqrt(users_per_arm))
    se_p = np.sqrt((sd_p_a ** 2 + sd_p_b ** 2) / users_per_arm)
    diff_p = float(p_b - p_a)

    r_a = rng.normal(mu_r_a, sd_r_a / np.sqrt(users_per_arm))
    r_b = rng.normal(mu_r_b, sd_r_b / np.sqrt(users_per_arm))
    se_r = np.sqrt((sd_r_a ** 2 + sd_r_b ** 2) / users_per_arm)
    rel_r = float((r_b - r_a) / max(r_a, 1e-6))
    se_rel_r = float(se_r / max(r_a, 1e-6))

    return ABTestResult(
        users_per_arm=users_per_arm,
        gbdt_purchases_per_user=float(p_a),
        neural_purchases_per_user=float(p_b),
        purchases_lift_abs=diff_p,
        purchases_lift_ci_95=(diff_p - 1.96 * se_p, diff_p + 1.96 * se_p),
        gbdt_revenue_per_user=float(r_a),
        neural_revenue_per_user=float(r_b),
        revenue_rel_lift=rel_r,
        revenue_rel_ci_95=(rel_r - 1.96 * se_rel_r, rel_r + 1.96 * se_rel_r),
    )


def evaluate_online_launch_rule(
    interleaving: InterleavingResult,
    ab_test: ABTestResult,
    min_pref: float = 0.50,
    max_rev_drop_lb: float = -0.01,
) -> OnlineLaunchDecision:
    """Apply Etsy's pre-registered two-stage launch rule (Section 4.3)."""
    interleaving_pass = interleaving.ci_95_low > min_pref
    purchases_pass = ab_test.purchases_lift_ci_95[0] > 0.0
    revenue_pass = ab_test.revenue_rel_ci_95[0] >= max_rev_drop_lb
    return OnlineLaunchDecision(
        interleaving_pass=interleaving_pass,
        purchases_pass=purchases_pass,
        revenue_guardrail_pass=revenue_pass,
        ship_neural_ranker=interleaving_pass and purchases_pass and revenue_pass,
    )
