"""Evaluation: risk-coverage curves (AURC) and calibration diagnostics."""

from .risk_coverage import (
    risk_coverage_curve,
    RiskCoverageCurve,
    selective_risk_at_coverage,
)
from .calibration import (
    regression_calibration_metrics,
    expected_calibration_error,
)

__all__ = [
    "risk_coverage_curve",
    "RiskCoverageCurve",
    "selective_risk_at_coverage",
    "regression_calibration_metrics",
    "expected_calibration_error",
]
