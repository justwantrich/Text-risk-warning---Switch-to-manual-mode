"""
End-to-end orchestration for contestability-aware selective ESG classification.

Wiring (see docs/RESEARCH_DESIGN_ESG.md):

    classifier.predict_panel(text)  ->  panel (n, M, K)
                                          |
                       decompose_panel -> total / aleatoric / epistemic
                                          |
    calib: total score + soft loss(q) + pillar group
                                          |
              GroupwiseSelectiveRiskController  ->  per-pillar certified thresholds
                                          |
    eval:  ContestabilityRouter(total, epistemic_fraction)
                 ->  ANSWER / MODEL_REVIEW / HUMAN_ADJUDICATE  (+ retrieved precedents)
                                          |
              contestability_report  ->  escalation-set validity

The only domain object you inject is a ``BaseTextClassifier`` backend (offline
sklearn ensemble or an LLM panel). Everything else — decomposition, per-pillar
risk control, budget-aware routing, audit — is shared.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..abstention import (
    GroupwiseSelectiveRiskController,
    GroupwiseAbstentionPolicy,
    soft_label_loss,
)
from ..routing import Action, ContestabilityRouter, DecisionRecord
from .classifier import BaseTextClassifier
from .contestability import (
    ContestabilityReport,
    contestability_report,
    from_panel,
    one_hot,
)
from .retrieval import CaseMemory
from .uncertainty import decompose_panel


@dataclass
class ESGReport:
    policy: GroupwiseAbstentionPolicy
    records: List[DecisionRecord]
    gamma: float
    contestability: Optional[ContestabilityReport] = None

    def action_counts(self) -> Dict[str, int]:
        counts = {a.value: 0 for a in (Action.ANSWER, Action.MODEL_REVIEW, Action.HUMAN_ADJUDICATE)}
        for r in self.records:
            counts[r.action.value] = counts.get(r.action.value, 0) + 1
        return counts

    def human_rate(self) -> float:
        n = len(self.records) or 1
        return self.action_counts().get(Action.HUMAN_ADJUDICATE.value, 0) / n

    def save_audit_log(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for r in self.records:
                fh.write(json.dumps(r.to_dict(), default=str) + "\n")

    def __str__(self) -> str:
        lines = [
            self.policy.summary(),
            f"router gamma={self.gamma:.3f} | human-adjudicate rate={self.human_rate():.1%}",
            f"routing on eval cases: {self.action_counts()}",
        ]
        if self.contestability is not None:
            lines.append(str(self.contestability))
        return "\n".join(lines)


class ESGSelectiveDecisionPipeline:
    """
    Parameters
    ----------
    classifier : BaseTextClassifier
        Backend exposing ``predict_panel(texts) -> (n, M, K)`` and ``label_names``.
    alpha, delta : float | dict
        Per-pillar (or shared) selective-risk guarantee
        ``P[selective_risk_pillar <= alpha] >= 1 - delta``.
    group_by : "pillar" | "none"
        Mondrian grouping for risk control. "pillar" gives a separate certified
        threshold per E/S/G/non-ESG (recommended).
    escalation_budget : float | None
        If set, the router's gamma is tuned so the HUMAN_ADJUDICATE rate on the
        calibration set is <= this fraction (budget-constrained HITL).
    gamma : float
        Epistemic-fraction cut-off used if ``escalation_budget`` is None.
    case_memory : CaseMemory | None
        If provided, deferred cases are annotated with retrieved precedents.
    retrieval_k : int
        Neighbours to retrieve for precedent / adjudication support.
    """

    def __init__(
        self,
        classifier: BaseTextClassifier,
        alpha=0.10,
        delta=0.05,
        group_by: str = "pillar",
        escalation_budget: Optional[float] = 0.15,
        gamma: float = 0.5,
        case_memory: Optional[CaseMemory] = None,
        retrieval_k: int = 5,
        min_group_size: int = 30,
    ):
        self.clf = classifier
        self.controller = GroupwiseSelectiveRiskController(
            alpha=alpha, delta=delta, min_group_size=min_group_size
        )
        self.group_by = group_by
        self.escalation_budget = escalation_budget
        self.gamma = gamma
        self.case_memory = case_memory
        self.retrieval_k = retrieval_k
        self.policy: Optional[GroupwiseAbstentionPolicy] = None
        self.router: Optional[ContestabilityRouter] = None

    # --- helpers ------------------------------------------------------------ #
    def _groups(self, pillars: Optional[Sequence[Any]], n: int) -> np.ndarray:
        if self.group_by == "pillar" and pillars is not None:
            return np.asarray(pillars, dtype=object)
        return np.zeros(n, dtype=int)

    def _q(self, panel: np.ndarray, q, labels) -> np.ndarray:
        """Resolve the target label distribution q(y|x).

        Priority: explicit q  >  one-hot gold labels  >  panel-mean proxy.
        The panel-mean proxy is circular (q from the decision panel) and is only a
        convenience for offline demos — for the paper pass a separate annotator
        panel or real multi-annotation. See docs section 8.
        """
        if q is not None:
            return np.asarray(q, dtype=float)
        if labels is not None:
            return one_hot(np.asarray(labels, dtype=int), panel.shape[2])
        return from_panel(panel)

    # --- step 1: calibrate -------------------------------------------------- #
    def calibrate(
        self,
        calib_texts: Sequence[str],
        pillars: Optional[Sequence[Any]] = None,
        labels: Optional[np.ndarray] = None,
        q: Optional[np.ndarray] = None,
    ) -> GroupwiseAbstentionPolicy:
        panel = self.clf.predict_panel(calib_texts)          # (n, M, K)
        decomp = decompose_panel(panel)
        scores = decomp.normalized_total()
        preds = decomp.predicted_label
        q_calib = self._q(panel, q, labels)
        losses = soft_label_loss(preds, q_calib)
        groups = self._groups(pillars, len(calib_texts))

        self.policy = self.controller.calibrate(scores, losses, groups)
        self.router = ContestabilityRouter(self.policy, gamma=self.gamma)
        if self.escalation_budget is not None:
            self.router.fit_gamma_for_budget(
                scores, decomp.epistemic_fraction, groups, budget=self.escalation_budget
            )
            self.gamma = self.router.gamma
        return self.policy

    # --- step 2: route ------------------------------------------------------ #
    def route(
        self,
        eval_texts: Sequence[str],
        pillars: Optional[Sequence[Any]] = None,
        case_ids: Optional[Sequence[str]] = None,
        q: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        attach_report: bool = True,
    ) -> ESGReport:
        if self.router is None:
            raise RuntimeError("Call calibrate(...) before route(...).")
        panel = self.clf.predict_panel(eval_texts)
        decomp = decompose_panel(panel)
        scores = decomp.normalized_total()
        frac = decomp.epistemic_fraction
        preds = decomp.predicted_label
        groups = self._groups(pillars, len(eval_texts))
        ids = case_ids or [str(i) for i in range(len(eval_texts))]

        # precedent retrieval for deferred cases (optional)
        precedents = None
        if self.case_memory is not None:
            precedents = self.case_memory.query(list(eval_texts), k=self.retrieval_k)

        records: List[DecisionRecord] = []
        for i in range(len(eval_texts)):
            extra: Dict[str, Any] = {
                "text": eval_texts[i][:300],
                "predicted_label_name": self.clf.label_names[int(preds[i])],
            }
            rec = self.router.route(
                case_id=ids[i],
                total_uncertainty=float(scores[i]),
                epistemic_fraction=float(frac[i]),
                prediction=int(preds[i]),
                group=groups[i],
                epistemic=float(decomp.epistemic[i]),
                aleatoric=float(decomp.aleatoric[i]),
                **extra,
            )
            # only carry precedents on cases that actually get deferred
            if precedents is not None and rec.action is not Action.ANSWER:
                rec.extra["retrieved_precedents"] = precedents[i].precedent_text()
                rec.extra["neighbor_agreement"] = precedents[i].neighbor_agreement
            records.append(rec)

        report = ESGReport(policy=self.policy, records=records, gamma=self.gamma)
        if attach_report:
            q_eval = self._q(panel, q, labels)
            report.contestability = contestability_report(records, q_eval)
        return report
