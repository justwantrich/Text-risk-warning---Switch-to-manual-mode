"""
Metrics for selective-prediction experiments.

The two axes a reviewer cares about for a *risk-control* method:

  VALIDITY   -- does the realized selective risk stay <= alpha as often as
                promised? Over many random splits, the empirical risk-violation
                rate P[ realized_risk > alpha ] must be <= delta. A method that
                violates more often than delta is INVALID regardless of accuracy.
  EFFICIENCY -- among valid methods, which answers MORE (higher coverage) at the
                same risk target? Measured by coverage and AURC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def realized_selective_risk(losses: np.ndarray, accept: np.ndarray) -> float:
    """Mean loss over accepted cases; NaN if nothing accepted."""
    accept = np.asarray(accept, dtype=bool)
    if accept.sum() == 0:
        return float("nan")
    return float(np.asarray(losses)[accept].mean())


def coverage(accept: np.ndarray) -> float:
    return float(np.asarray(accept, dtype=bool).mean())


def aurc(scores: np.ndarray, losses: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better). Score-quality metric.

    Independent of any abstention threshold: it measures how well the score
    *ranks* cases by difficulty, which is the quantity ablations on the
    uncertainty score should move.
    """
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    order = np.argsort(scores)
    l = losses[order]
    risks = np.cumsum(l) / np.arange(1, len(l) + 1)
    covs = np.arange(1, len(l) + 1) / len(l)
    trapz = np.trapz if hasattr(np, "trapz") else np.trapezoid
    return float(trapz(risks, covs))


@dataclass
class TrialResult:
    method: str
    realized_risk: float
    coverage: float
    certified: bool


def summarize_trials(results, alpha: float, delta: float):
    """Aggregate per-method trial results into a validity/efficiency table row.

    Returns a list of dict rows (one per method) with:
      violation_rate : P[realized_risk > alpha]   (target: <= delta)
      valid          : violation_rate <= delta
      mean_coverage  : average fraction answered (efficiency, higher better)
      mean_risk      : average realized selective risk
      abstain_rate   : fraction of trials where the method answered nothing
    """
    import pandas as pd

    df = pd.DataFrame([r.__dict__ for r in results])
    rows = []
    for method, g in df.groupby("method", sort=False):
        answered = g["realized_risk"].notna()
        # a trial that abstains on everything trivially satisfies the risk bound
        viol = (g["realized_risk"] > alpha).fillna(False)
        rows.append(
            {
                "method": method,
                "violation_rate": float(viol.mean()),
                "valid": bool(viol.mean() <= delta + 1e-9),
                "mean_coverage": float(g["coverage"].mean()),
                "median_coverage": float(g["coverage"].median()),
                "mean_risk": float(g.loc[answered, "realized_risk"].mean())
                if answered.any()
                else float("nan"),
                "abstain_all_rate": float((~answered).mean()),
                "cert_rate": float(g["certified"].mean()),
                "n_trials": int(len(g)),
            }
        )
    return rows
