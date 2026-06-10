"""
SelectiveDecisionPipeline — end-to-end orchestration.

Wiring (see README architecture diagram):

    uncertainty model  ->  scores
                              |
    held-out calib (scores, losses)  ->  SelectiveRiskController  ->  AbstentionPolicy
                                                                          |
    new cases (scores, predictions)  ->  DecisionRouter  ->  DecisionRecords + audit log
                                                                          |
                                          risk_coverage_curve / calibration metrics (eval)

The pipeline is domain-agnostic: the only domain-specific objects you inject are
(1) an uncertainty model exposing ``uncertainty_score`` and optionally
``interval``/``predict``, and (2) a loss function. Everything else — calibration,
the risk guarantee, routing, evaluation — is shared across carbon, palm oil,
energy, metals, industrial-park, and LLM-decision use cases.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

from .abstention import AbstentionPolicy, SelectiveRiskController
from .evaluation.risk_coverage import RiskCoverageCurve, risk_coverage_curve
from .routing import Action, DecisionRecord, DecisionRouter


@dataclass
class PipelineReport:
    policy: AbstentionPolicy
    risk_coverage: RiskCoverageCurve
    records: List[DecisionRecord]

    def action_counts(self) -> dict:
        counts = {a.value: 0 for a in Action}
        for r in self.records:
            counts[r.action.value] += 1
        return counts

    def save_audit_log(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for r in self.records:
                fh.write(json.dumps(r.to_dict(), default=str) + "\n")

    def __str__(self) -> str:
        return (
            f"{self.policy.summary()}\n"
            f"empirical AURC={self.risk_coverage.aurc:.4f}\n"
            f"routing on new cases: {self.action_counts()}"
        )


class SelectiveDecisionPipeline:
    def __init__(
        self,
        uncertainty_model,
        loss_fn: Callable[..., np.ndarray],
        alpha: float = 0.10,
        delta: float = 0.05,
        review_margin: Optional[float] = None,
    ):
        """
        Parameters
        ----------
        uncertainty_model : object
            Must expose ``uncertainty_score(X) -> (n,)``. May also expose
            ``interval(X)`` (regression path) and/or ``predict(X)``.
        loss_fn : callable
            Maps ground truth + predictions to per-instance loss in [0, 1].
            Called as ``loss_fn(y_true, **prediction_kwargs)`` at calibration.
        alpha, delta : float
            Risk guarantee:  P[selective_risk <= alpha] >= 1 - delta.
        review_margin : float, optional
            Soft-review band passed to DecisionRouter.
        """
        self.model = uncertainty_model
        self.loss_fn = loss_fn
        self.controller = SelectiveRiskController(alpha=alpha, delta=delta)
        self.review_margin = review_margin
        self.policy: Optional[AbstentionPolicy] = None
        self.router: Optional[DecisionRouter] = None

    # --- step 1: calibrate the abstention threshold ------------------------- #
    def calibrate(
        self, calib_scores: np.ndarray, calib_losses: np.ndarray
    ) -> AbstentionPolicy:
        self.policy = self.controller.calibrate(calib_scores, calib_losses)
        self.router = DecisionRouter(self.policy, review_margin=self.review_margin)
        return self.policy

    # --- step 2: route new cases ------------------------------------------- #
    def route_batch(
        self,
        scores: np.ndarray,
        predictions: Optional[Sequence[Any]] = None,
        intervals: Optional[Sequence[tuple]] = None,
        case_ids: Optional[Sequence[str]] = None,
    ) -> List[DecisionRecord]:
        if self.router is None:
            raise RuntimeError("Call calibrate(...) before routing.")
        scores = np.asarray(scores, dtype=float)
        n = len(scores)
        case_ids = case_ids or [str(i) for i in range(n)]
        records = []
        for i in range(n):
            records.append(
                self.router.route(
                    case_id=case_ids[i],
                    uncertainty_score=scores[i],
                    prediction=None if predictions is None else predictions[i],
                    interval=None if intervals is None else intervals[i],
                )
            )
        return records

    # --- convenience: full run with evaluation ----------------------------- #
    def run(
        self,
        calib_scores: np.ndarray,
        calib_losses: np.ndarray,
        test_scores: np.ndarray,
        test_predictions: Optional[Sequence[Any]] = None,
        test_intervals: Optional[Sequence[tuple]] = None,
    ) -> PipelineReport:
        policy = self.calibrate(calib_scores, calib_losses)
        rc = risk_coverage_curve(calib_scores, calib_losses)
        records = self.route_batch(
            test_scores, predictions=test_predictions, intervals=test_intervals
        )
        return PipelineReport(policy=policy, risk_coverage=rc, records=records)
