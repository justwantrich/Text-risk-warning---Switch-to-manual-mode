"""
Risk-coverage evaluation — the right metric for selective prediction.

Accuracy alone is the wrong yardstick for an abstaining system. What matters is
the trade-off between:

    coverage = fraction of cases the AI chose to answer
    selective risk = loss averaged over ONLY the answered cases

Sweeping the abstention threshold traces a risk-coverage curve. We also compute
the Area Under the Risk-Coverage curve (AURC) — lower is better — which is the
standard scalar summary from El-Yaniv & Wiener (2010) and Geifman & El-Yaniv.

These utilities have no third-party dependency beyond numpy so they run anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class RiskCoverageCurve:
    coverages: np.ndarray   # increasing in [0, 1]
    risks: np.ndarray       # selective risk at each coverage
    thresholds: np.ndarray  # the score threshold that produced each point
    aurc: float             # area under risk-coverage curve

    def operating_point(self, target_risk: float) -> Tuple[float, float, float]:
        """Max coverage whose selective risk <= target_risk (empirical).

        Returns (coverage, risk, threshold). Useful as a sanity check against
        the statistically-certified threshold from SelectiveRiskController.
        """
        ok = self.risks <= target_risk
        if not ok.any():
            return 0.0, float("nan"), float(self.thresholds.min())
        idx = np.where(ok)[0]
        best = idx[np.argmax(self.coverages[idx])]
        return (
            float(self.coverages[best]),
            float(self.risks[best]),
            float(self.thresholds[best]),
        )


def risk_coverage_curve(
    scores: np.ndarray, losses: np.ndarray, n_points: int = 100
) -> RiskCoverageCurve:
    """
    Parameters
    ----------
    scores : (n,) uncertainty scores (higher = more uncertain)
    losses : (n,) per-instance loss in [0, 1]
    """
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    order = np.argsort(scores)  # answer the most-confident first
    losses_sorted = losses[order]
    scores_sorted = scores[order]
    n = len(scores)

    # cumulative selective risk as we admit more (less confident) cases
    cum_loss = np.cumsum(losses_sorted)
    counts = np.arange(1, n + 1)
    risks_full = cum_loss / counts
    coverages_full = counts / n

    # subsample to n_points for a tidy curve
    idx = np.linspace(0, n - 1, min(n_points, n)).astype(int)
    coverages = coverages_full[idx]
    risks = risks_full[idx]
    thresholds = scores_sorted[idx]

    # AURC via trapezoid over the full curve
    aurc = float(np.trapz(risks_full, coverages_full)) if hasattr(np, "trapz") else float(
        np.trapezoid(risks_full, coverages_full)
    )
    return RiskCoverageCurve(coverages, risks, thresholds, aurc)


def selective_risk_at_coverage(
    scores: np.ndarray, losses: np.ndarray, coverage: float
) -> float:
    """Empirical selective risk if we answer the most-confident ``coverage`` frac."""
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    n = len(scores)
    k = max(1, int(round(coverage * n)))
    order = np.argsort(scores)[:k]
    return float(losses[order].mean())
