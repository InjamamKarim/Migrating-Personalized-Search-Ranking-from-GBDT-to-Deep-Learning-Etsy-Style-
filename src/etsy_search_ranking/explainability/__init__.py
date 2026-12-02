"""Explainable AI for neural ranking: NEAT-IR, Listwise RankingSHAP, Attention Audit, and Counterfactuals."""

from .attention_audit import AttentionAuditReport, run_attention_audit
from .listwise_shap import (
    CounterfactualExplanation,
    ListwiseShapReport,
    compute_listwise_shap,
    find_counterfactual_adjustment,
)
from .neat_ir import NeatIrReport, run_neat_ir_audit

__all__ = [
    "AttentionAuditReport",
    "CounterfactualExplanation",
    "ListwiseShapReport",
    "NeatIrReport",
    "compute_listwise_shap",
    "find_counterfactual_adjustment",
    "run_attention_audit",
    "run_neat_ir_audit",
]
