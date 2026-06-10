"""
selective_decision — calibrated abstention & human-handoff for high-risk AI.

A domain-general framework that answers: *"When should the AI decide, and when
should it abstain and defer to a human?"* using distribution-free uncertainty
estimates and finite-sample risk guarantees.

Built on mature open-source components (MAPIE, crepes, Nixtla, LM-Polygraph,
netcal, uncertainty-toolbox) — see README for the full provenance.
"""

from .abstention import (
    AbstentionPolicy,
    SelectiveRiskController,
    GroupwiseAbstentionPolicy,
    GroupwiseSelectiveRiskController,
    absolute_error_loss,
    interval_miss_loss,
    label_mismatch_loss,
    soft_label_loss,
    hoeffding_bentkus_pvalue,
)
from .routing import Action, DecisionRecord, DecisionRouter, ContestabilityRouter
from .pipeline import SelectiveDecisionPipeline, PipelineReport
from .evaluation.risk_coverage import risk_coverage_curve, RiskCoverageCurve

__all__ = [
    "AbstentionPolicy",
    "SelectiveRiskController",
    "GroupwiseAbstentionPolicy",
    "GroupwiseSelectiveRiskController",
    "absolute_error_loss",
    "interval_miss_loss",
    "label_mismatch_loss",
    "soft_label_loss",
    "hoeffding_bentkus_pvalue",
    "Action",
    "DecisionRecord",
    "DecisionRouter",
    "ContestabilityRouter",
    "SelectiveDecisionPipeline",
    "PipelineReport",
    "risk_coverage_curve",
    "RiskCoverageCurve",
]

__version__ = "0.1.0"
