"""
Contestability-aware selective ESG classification (Direction 3, ESG-text path).

Reframes ESG disclosure classification as a *contestable decision* problem: split
epistemic ("the model doesn't know") from aleatoric/ambiguity ("the text is
genuinely contestable") and route each case under a distribution-free, per-pillar
selective-risk guarantee, calibrated against a human label distribution q(y|x)
rather than a single gold label.

See docs/RESEARCH_DESIGN_ESG.md for the full narrative and the paper skeleton.
"""

from .data import ESGData, load_esg, calib_test_split
from .classifier import (
    BaseTextClassifier,
    SklearnEnsembleClassifier,
    LLMPanelClassifier,
    default_label_parser,
)
from .uncertainty import (
    UncertaintyDecomposition,
    decompose_panel,
    panel_from_label_samples,
)
from .contestability import (
    from_panel,
    from_annotations,
    one_hot,
    contestability_score,
    contestability_report,
    ContestabilityReport,
)
from .retrieval import CaseMemory, RetrievalResult, RetrievedCase, agreement_buckets
from .pipeline import ESGSelectiveDecisionPipeline, ESGReport

__all__ = [
    "ESGData",
    "load_esg",
    "calib_test_split",
    "BaseTextClassifier",
    "SklearnEnsembleClassifier",
    "LLMPanelClassifier",
    "default_label_parser",
    "UncertaintyDecomposition",
    "decompose_panel",
    "panel_from_label_samples",
    "from_panel",
    "from_annotations",
    "one_hot",
    "contestability_score",
    "contestability_report",
    "ContestabilityReport",
    "CaseMemory",
    "RetrievalResult",
    "RetrievedCase",
    "agreement_buckets",
    "ESGSelectiveDecisionPipeline",
    "ESGReport",
]
