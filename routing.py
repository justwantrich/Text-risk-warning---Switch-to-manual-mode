"""
The decision protocol: turn a calibrated policy into an auditable action.

Given an AbstentionPolicy (from SelectiveRiskController) and a per-instance
uncertainty score, route each case to one of three outcomes:

    ANSWER   -- the AI's decision is emitted (risk certified <= alpha)
    ESCALATE -- defer to a human expert (uncertainty above the certified band)
    REVIEW   -- optional middle tier: emit the AI answer but flag for audit

Every routed decision carries an audit record so the whole pipeline is traceable
for regulatory / compliance review — which is the entire point of the framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, Optional

from .abstention import AbstentionPolicy


class Action(str, Enum):
    ANSWER = "answer"
    REVIEW = "review"
    ESCALATE = "escalate"
    # Contestability-aware actions (ESG text path): a deferred case is split by
    # *why* the system is unsure, so it reaches the right recipient.
    MODEL_REVIEW = "model_review"        # epistemic-dominated: retrieve / active-learn
    HUMAN_ADJUDICATE = "human_adjudicate"  # aleatoric-dominated: genuinely contestable


@dataclass
class DecisionRecord:
    case_id: str
    action: Action
    uncertainty_score: float
    threshold: float
    prediction: Any = None
    interval: Optional[tuple] = None
    rationale: str = ""
    policy_alpha: float = 0.0
    policy_delta: float = 0.0
    # Contestability-aware fields (populated by ContestabilityRouter; default-safe
    # so the regression/forecasting records are unchanged).
    epistemic: Optional[float] = None
    aleatoric: Optional[float] = None
    epistemic_fraction: Optional[float] = None
    group: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value
        return d


class DecisionRouter:
    """
    Parameters
    ----------
    policy : AbstentionPolicy
        The certified answer/abstain threshold.
    review_margin : float, optional
        If set in (0, 1], cases whose score is within ``review_margin`` of the
        threshold (relative to the answered band) are routed to REVIEW instead of
        ANSWER — an audited soft zone below the hard escalation boundary.
    """

    def __init__(self, policy: AbstentionPolicy, review_margin: Optional[float] = None):
        self.policy = policy
        self.review_margin = review_margin

    def route(
        self,
        case_id: str,
        uncertainty_score: float,
        prediction: Any = None,
        interval: Optional[tuple] = None,
        **extra: Any,
    ) -> DecisionRecord:
        lam = self.policy.threshold
        score = float(uncertainty_score)

        if score > lam:
            action = Action.ESCALATE
            rationale = (
                f"uncertainty {score:.4g} exceeds certified threshold {lam:.4g}; "
                f"deferring to human expert to keep selective risk <= "
                f"{self.policy.alpha} @ {1 - self.policy.delta:.0%} confidence."
            )
        elif self.review_margin is not None and score > lam * (1 - self.review_margin):
            action = Action.REVIEW
            rationale = (
                f"uncertainty {score:.4g} within review margin of threshold "
                f"{lam:.4g}; AI answer emitted but flagged for human audit."
            )
        else:
            action = Action.ANSWER
            rationale = (
                f"uncertainty {score:.4g} within certified band; AI answers with "
                f"risk guarantee."
            )

        return DecisionRecord(
            case_id=case_id,
            action=action,
            uncertainty_score=score,
            threshold=lam,
            prediction=prediction,
            interval=interval,
            rationale=rationale,
            policy_alpha=self.policy.alpha,
            policy_delta=self.policy.delta,
            extra=extra,
        )


class ContestabilityRouter:
    """Three-way router that defers *for a reason*.

    Given a (possibly per-pillar) abstention policy on the **total** uncertainty
    and an **epistemic fraction**  f(x) = I(x) / H_tot(x)  in [0, 1] from the
    uncertainty decomposition, route each case:

        total <= lambda*                 -> ANSWER            (risk certified)
        total >  lambda*, f >= gamma     -> MODEL_REVIEW      (knowledge gap:
                                            retrieve precedents / active-learn)
        total >  lambda*, f <  gamma     -> HUMAN_ADJUDICATE  (genuinely contestable)

    ``gamma`` is the epistemic-fraction cut-off. It can be set directly, or chosen
    to satisfy a human-escalation **budget** via :meth:`fit_gamma_for_budget` —
    turning "human-in-the-loop" into an explicit constrained policy rather than a
    slogan.

    ``policy`` is either an :class:`AbstentionPolicy` (one shared threshold) or a
    :class:`GroupwiseAbstentionPolicy` (per-pillar thresholds); in the latter case
    pass ``group`` per case so the right pillar threshold is applied.
    """

    def __init__(self, policy, gamma: float = 0.5):
        self.policy = policy
        self.gamma = float(gamma)

    def _threshold_for(self, group) -> float:
        # Duck-typed: GroupwiseAbstentionPolicy exposes policy_for(group).
        if hasattr(self.policy, "policy_for"):
            return self.policy.policy_for(group).threshold
        return self.policy.threshold

    def _alpha_delta_for(self, group):
        if hasattr(self.policy, "policy_for"):
            p = self.policy.policy_for(group)
            return p.alpha, p.delta
        return self.policy.alpha, self.policy.delta

    def fit_gamma_for_budget(
        self,
        total_uncertainty,
        epistemic_fraction,
        groups=None,
        budget: float = 0.15,
    ) -> float:
        """Pick the largest gamma s.t. the HUMAN_ADJUDICATE rate <= ``budget``.

        Among deferred cases (total > lambda*), a case is escalated to a human iff
        its epistemic fraction < gamma. Raising gamma sends *more* deferred cases
        to humans; this finds the largest gamma whose human rate stays within the
        budget (maximising the share that goes to the cheaper model-review path
        while honouring the expert-time constraint). Sets and returns ``self.gamma``.
        """
        import numpy as _np

        tot = _np.asarray(total_uncertainty, dtype=float)
        frac = _np.asarray(epistemic_fraction, dtype=float)
        n = len(tot)
        if groups is None:
            groups = _np.zeros(n, dtype=int)
        groups = _np.asarray(groups)

        deferred = _np.array(
            [tot[i] > self._threshold_for(groups[i]) for i in range(n)]
        )
        if not deferred.any():
            self.gamma = 0.0
            return self.gamma

        cand = _np.unique(_np.concatenate([[0.0, 1.0], frac[deferred]]))
        best = 0.0
        for g in _np.sort(cand):
            human_rate = float((deferred & (frac < g)).sum()) / n
            if human_rate <= budget:
                best = float(g)
            else:
                break
        self.gamma = best
        return self.gamma

    def route(
        self,
        case_id: str,
        total_uncertainty: float,
        epistemic_fraction: float,
        prediction: Any = None,
        group: Any = None,
        epistemic: Optional[float] = None,
        aleatoric: Optional[float] = None,
        **extra: Any,
    ) -> DecisionRecord:
        lam = self._threshold_for(group)
        alpha, delta = self._alpha_delta_for(group)
        tot = float(total_uncertainty)
        frac = float(epistemic_fraction)

        if tot <= lam:
            action = Action.ANSWER
            rationale = (
                f"total uncertainty {tot:.4g} within certified band (<= {lam:.4g}); "
                f"AI answers with selective risk <= {alpha} @ {1 - delta:.0%}."
            )
        elif frac >= self.gamma:
            action = Action.MODEL_REVIEW
            rationale = (
                f"deferred (uncertainty {tot:.4g} > {lam:.4g}) and epistemic-dominated "
                f"(epistemic fraction {frac:.2f} >= gamma {self.gamma:.2f}): a knowledge "
                f"gap a better model / retrieved precedent may resolve -> model review."
            )
        else:
            action = Action.HUMAN_ADJUDICATE
            rationale = (
                f"deferred (uncertainty {tot:.4g} > {lam:.4g}) and aleatoric-dominated "
                f"(epistemic fraction {frac:.2f} < gamma {self.gamma:.2f}): genuinely "
                f"contestable -> escalate to a human to adjudicate."
            )

        return DecisionRecord(
            case_id=case_id,
            action=action,
            uncertainty_score=tot,
            threshold=lam,
            prediction=prediction,
            rationale=rationale,
            policy_alpha=alpha,
            policy_delta=delta,
            epistemic=epistemic,
            aleatoric=aleatoric,
            epistemic_fraction=frac,
            group=group,
            extra=extra,
        )
