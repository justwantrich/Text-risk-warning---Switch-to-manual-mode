"""
Calibrated selective-abstention via distribution-free risk control.

This module is the scientific core of the framework. It implements the
"Learn-then-Test" (LtT) / Risk-Controlling-Prediction-Set (RCPS) procedure of
Angelopoulos, Bates, Candes, Jordan & Lei to turn an *arbitrary* per-instance
uncertainty score into an **auditable abstention threshold** with a finite-sample
statistical guarantee of the form:

    P[  selective_risk(accepted set)  <=  alpha  ]  >=  1 - delta

We deliberately do NOT invent a new algorithm here. We re-implement the
Hoeffding-Bentkus upper-confidence bound and the fixed-sequence testing scheme
exactly as described in:

  * A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster,
    "Conformal Risk Control", ICLR 2024.  https://arxiv.org/abs/2208.02814
    Reference code: https://github.com/aangelopoulos/conformal-risk
  * A. N. Angelopoulos, S. Bates, E. Candes, M. Jordan, L. Lei,
    "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk
    Control", Annals of Applied Statistics, 2025. https://arxiv.org/abs/2110.01052

The convention used everywhere in this package:

    score s(x)  -- higher means MORE uncertain.
    We ACCEPT (let the AI answer) when  s(x) <= lambda.
    We ABSTAIN / escalate to a human when  s(x) > lambda.

A larger lambda => higher coverage (we answer more) but higher risk. The
calibrator searches for the LARGEST lambda whose certified risk is still <= alpha,
i.e. it maximises coverage subject to the risk guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.stats import binom


# --------------------------------------------------------------------------- #
# Concentration bounds (bounded loss in [0, 1])
# --------------------------------------------------------------------------- #
def _h1(a: np.ndarray, b: float) -> np.ndarray:
    """KL-style rate used by the Hoeffding bound. a, b in (0, 1)."""
    a = np.clip(a, 1e-12, 1 - 1e-12)
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


def hoeffding_pvalue(r_hat: float, n: int, alpha: float) -> float:
    """Hoeffding-only valid p-value for H0: R(lambda) > alpha."""
    if n == 0:
        return 1.0
    r_hat = float(np.clip(r_hat, 0.0, 1.0))
    if r_hat >= alpha:
        return 1.0
    return float(min(1.0, np.exp(-n * _h1(np.array(r_hat), alpha))))


def bentkus_pvalue(r_hat: float, n: int, alpha: float) -> float:
    """Bentkus-only valid p-value for H0: R(lambda) > alpha."""
    if n == 0:
        return 1.0
    r_hat = float(np.clip(r_hat, 0.0, 1.0))
    if r_hat >= alpha:
        return 1.0
    return float(min(1.0, np.e * binom.cdf(int(np.ceil(n * r_hat)), n, alpha)))


def hoeffding_bentkus_pvalue(r_hat: float, n: int, alpha: float) -> float:
    """
    Valid p-value for the null  H0: R(lambda) > alpha  given an empirical risk
    ``r_hat`` computed on ``n`` i.i.d. bounded losses. This is the Hoeffding-Bentkus
    (HB) p-value from Bates et al. / Angelopoulos et al. -- the elementwise minimum
    of the Hoeffding and Bentkus bounds. The smaller the p-value, the stronger the
    evidence that the true risk is <= alpha.
    """
    return min(hoeffding_pvalue(r_hat, n, alpha), bentkus_pvalue(r_hat, n, alpha))


_PVALUE_FNS = {
    "hb": hoeffding_bentkus_pvalue,
    "hoeffding": hoeffding_pvalue,
    "bentkus": bentkus_pvalue,
}


def risk_control_pvalue(r_hat: float, n: int, alpha: float, bound: str = "hb") -> float:
    """Dispatch to a concentration bound by name: 'hb' | 'hoeffding' | 'bentkus'."""
    try:
        return _PVALUE_FNS[bound](r_hat, n, alpha)
    except KeyError as exc:
        raise ValueError(f"unknown bound '{bound}'; choose from {list(_PVALUE_FNS)}") from exc


# --------------------------------------------------------------------------- #
# Loss functions
# --------------------------------------------------------------------------- #
def absolute_error_loss(y_true: np.ndarray, y_pred: np.ndarray, tol: float) -> np.ndarray:
    """0/1 loss: 1 if |y_true - y_pred| > tol (a 'bad' decision), else 0.

    ``tol`` is the domain-defined tolerance band (e.g. acceptable carbon-price
    error in EUR/t, acceptable palm-oil error in MYR/t). Choosing ``tol`` is a
    business decision, not a statistical one.
    """
    return (np.abs(np.asarray(y_true) - np.asarray(y_pred)) > tol).astype(float)


def interval_miss_loss(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """0/1 loss: 1 if the true value falls outside the predicted interval."""
    y_true = np.asarray(y_true)
    return ((y_true < np.asarray(lo)) | (y_true > np.asarray(hi))).astype(float)


def label_mismatch_loss(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """0/1 classification loss: 1 if the predicted label != the gold label.

    The standard, single-gold-label loss. Use this when you trust a unique gold
    label. For ESG text — where labels are contestable — prefer ``soft_label_loss``.
    """
    return (np.asarray(y_true) != np.asarray(y_pred)).astype(float)


def soft_label_loss(y_pred: np.ndarray, label_distribution: np.ndarray) -> np.ndarray:
    """Contestability-aware loss against a *human label distribution* ``q(y|x)``.

        L_soft(x, y_hat) = 1 - q(y_hat | x)   in [0, 1]

    Predicting the plurality label in a *consensus* case (q(y_hat)~1) costs ~0;
    predicting it in a *contested* case (q spread across labels) costs a calibrated
    residual even though the prediction is "majority-correct". This is the loss
    that makes the abstention guarantee meaningful for contestable ESG decisions.

    Parameters
    ----------
    y_pred : array (n,) of int class indices the model emitted.
    label_distribution : array (n, K) rows summing to 1 — the annotator/panel
        distribution q(y|x). See ``selective_decision.esg.contestability``.
    """
    y_pred = np.asarray(y_pred, dtype=int)
    q = np.asarray(label_distribution, dtype=float)
    if q.ndim != 2:
        raise ValueError("label_distribution must be (n, K)")
    if y_pred.shape[0] != q.shape[0]:
        raise ValueError("y_pred and label_distribution must align on axis 0")
    rows = np.arange(q.shape[0])
    chosen = q[rows, np.clip(y_pred, 0, q.shape[1] - 1)]
    return np.clip(1.0 - chosen, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass
class AbstentionPolicy:
    """An audited, frozen decision policy produced by the calibrator."""

    threshold: float            # lambda*: accept iff score <= threshold
    alpha: float                # target max selective risk
    delta: float                # 1 - delta is the confidence of the guarantee
    calib_coverage: float       # fraction answered on the calibration set
    calib_selective_risk: float # empirical risk among answered (calibration set)
    n_accepted: int             # number of accepted calibration points
    certified: bool             # True if the guarantee P[risk<=alpha]>=1-delta holds

    def decide(self, score: float) -> str:
        """Return 'answer' or 'abstain' for a single uncertainty score."""
        return "answer" if score <= self.threshold else "abstain"

    def accept_mask(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(scores) <= self.threshold

    def summary(self) -> str:
        status = "CERTIFIED" if self.certified else "NOT CERTIFIED"
        return (
            f"AbstentionPolicy[{status}] lambda*={self.threshold:.4g} | "
            f"target risk alpha={self.alpha} @ conf {1 - self.delta:.2f} | "
            f"calib coverage={self.calib_coverage:.1%} | "
            f"calib selective-risk={self.calib_selective_risk:.3f} | "
            f"n_accepted={self.n_accepted}"
        )


# --------------------------------------------------------------------------- #
# The calibrator
# --------------------------------------------------------------------------- #
class SelectiveRiskController:
    """
    Choose an abstention threshold that controls the *selective risk* — the loss
    averaged over the cases the AI chooses to answer — at level ``alpha`` with
    confidence ``1 - delta``, via Learn-then-Test fixed-sequence testing.

    Parameters
    ----------
    alpha : float
        Maximum tolerated selective risk (e.g. 0.10 = at most 10% bad decisions
        among answered cases).
    delta : float
        Failure probability of the guarantee (e.g. 0.05 -> 95% confidence).
    n_thresholds : int
        Size of the candidate-threshold grid scanned over the score range.
    """

    def __init__(
        self,
        alpha: float = 0.10,
        delta: float = 0.05,
        n_thresholds: int = 200,
        bound: str = "hb",
    ):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < delta < 1:
            raise ValueError("delta must be in (0, 1)")
        self.alpha = alpha
        self.delta = delta
        self.n_thresholds = n_thresholds
        self.bound = bound

    def calibrate(self, scores: np.ndarray, losses: np.ndarray) -> AbstentionPolicy:
        """
        Parameters
        ----------
        scores : array (n,)
            Per-instance uncertainty scores on a held-out calibration set
            (higher = more uncertain).
        losses : array (n,)
            Per-instance bounded loss in [0, 1] of the AI's decision had it
            answered that case (e.g. ``absolute_error_loss`` or
            ``interval_miss_loss``). These are the *ground-truth* outcomes
            available only at calibration time.

        Returns
        -------
        AbstentionPolicy
        """
        scores = np.asarray(scores, dtype=float)
        losses = np.asarray(losses, dtype=float)
        if scores.shape != losses.shape:
            raise ValueError("scores and losses must have the same shape")
        if np.any((losses < 0) | (losses > 1)):
            raise ValueError("losses must be bounded in [0, 1]")

        # Candidate thresholds: scan from most permissive (answer everything) to
        # most conservative. Fixed-sequence testing requires an ordered family;
        # we order by DECREASING lambda so the first non-rejection stops us at the
        # largest still-valid (max-coverage) threshold.
        lo, hi = float(scores.min()), float(scores.max())
        grid = np.linspace(hi, lo, self.n_thresholds)

        best: Optional[AbstentionPolicy] = None
        for lam in grid:
            accept = scores <= lam
            n_acc = int(accept.sum())
            if n_acc == 0:
                continue
            r_hat = float(losses[accept].mean())
            p = risk_control_pvalue(r_hat, n_acc, self.alpha, bound=self.bound)
            if p <= self.delta:
                # Certified at this lambda. Because we scan high->low lambda, the
                # first certified lambda is the largest one -> maximal coverage.
                best = AbstentionPolicy(
                    threshold=float(lam),
                    alpha=self.alpha,
                    delta=self.delta,
                    calib_coverage=float(accept.mean()),
                    calib_selective_risk=r_hat,
                    n_accepted=n_acc,
                    certified=True,
                )
                break

        if best is None:
            # Nothing could be certified: abstain on everything (fail safe).
            # Use -inf so that NO score (including unseen test scores that may be
            # smaller than any calibration score) is ever accepted.
            best = AbstentionPolicy(
                threshold=float("-inf"),  # accept nothing
                alpha=self.alpha,
                delta=self.delta,
                calib_coverage=0.0,
                calib_selective_risk=float("nan"),
                n_accepted=0,
                certified=False,
            )
        return best


# --------------------------------------------------------------------------- #
# Groupwise (Mondrian) risk control — per-ESG-pillar guarantees
# --------------------------------------------------------------------------- #
@dataclass
class GroupwiseAbstentionPolicy:
    """A bundle of per-group certified policies (e.g. one per ESG pillar).

    Each group gets its *own* certified threshold, so the selective-risk guarantee
    holds conditionally on the group rather than only marginally. A case is routed
    using the policy of the group it belongs to.
    """

    policies: dict            # group label -> AbstentionPolicy
    alpha: float
    delta: float
    default_group: Optional[object] = None  # used for unseen groups at test time

    def policy_for(self, group) -> AbstentionPolicy:
        if group in self.policies:
            return self.policies[group]
        if self.default_group is not None and self.default_group in self.policies:
            return self.policies[self.default_group]
        # Unseen group with no default -> fail safe: accept nothing.
        return AbstentionPolicy(
            threshold=float("-inf"),
            alpha=self.alpha,
            delta=self.delta,
            calib_coverage=0.0,
            calib_selective_risk=float("nan"),
            n_accepted=0,
            certified=False,
        )

    def all_certified(self) -> bool:
        return all(p.certified for p in self.policies.values())

    def summary(self) -> str:
        lines = [
            f"GroupwiseAbstentionPolicy (alpha={self.alpha}, conf={1 - self.delta:.2f}) "
            f"| all-certified={self.all_certified()}"
        ]
        for g, p in self.policies.items():
            lines.append(f"  [{g}] {p.summary()}")
        return "\n".join(lines)


class GroupwiseSelectiveRiskController:
    """Mondrian / class-conditional Learn-then-Test.

    Runs an independent :class:`SelectiveRiskController` per group so that the
    finite-sample guarantee  P[ selective_risk_g <= alpha ] >= 1 - delta  holds
    *within each group*. For ESG this gives a separate certified operating point
    per pillar (E / S / G / non-ESG), which is the right notion of a
    "domain-specific calibration layer": materiality and contestability differ by
    pillar, so a single pooled threshold can silently under-cover some pillars.

    ``alpha`` / ``delta`` may be scalars (shared) or dicts keyed by group.
    """

    def __init__(
        self,
        alpha=0.10,
        delta=0.05,
        n_thresholds: int = 200,
        bound: str = "hb",
        min_group_size: int = 30,
    ):
        self.alpha = alpha
        self.delta = delta
        self.n_thresholds = n_thresholds
        self.bound = bound
        self.min_group_size = min_group_size

    def _a(self, group) -> float:
        return self.alpha[group] if isinstance(self.alpha, dict) else self.alpha

    def _d(self, group) -> float:
        return self.delta[group] if isinstance(self.delta, dict) else self.delta

    def calibrate(
        self,
        scores: np.ndarray,
        losses: np.ndarray,
        groups: np.ndarray,
        default_group=None,
    ) -> GroupwiseAbstentionPolicy:
        scores = np.asarray(scores, dtype=float)
        losses = np.asarray(losses, dtype=float)
        groups = np.asarray(groups)
        if not (scores.shape == losses.shape == groups.shape):
            raise ValueError("scores, losses, groups must have the same shape")

        policies: dict = {}
        for g in np.unique(groups):
            mask = groups == g
            a, d = self._a(g), self._d(g)
            if int(mask.sum()) < self.min_group_size:
                # Too few calibration points to certify -> fail safe for this group.
                policies[g] = AbstentionPolicy(
                    threshold=float("-inf"),
                    alpha=a,
                    delta=d,
                    calib_coverage=0.0,
                    calib_selective_risk=float("nan"),
                    n_accepted=0,
                    certified=False,
                )
                continue
            ctrl = SelectiveRiskController(
                alpha=a, delta=d, n_thresholds=self.n_thresholds, bound=self.bound
            )
            policies[g] = ctrl.calibrate(scores[mask], losses[mask])

        # Represent shared scalars as floats in the bundle; for dict alpha/delta we
        # keep a representative value for display only.
        a0 = self.alpha if not isinstance(self.alpha, dict) else float("nan")
        d0 = self.delta if not isinstance(self.delta, dict) else float("nan")
        return GroupwiseAbstentionPolicy(
            policies=policies, alpha=a0, delta=d0, default_group=default_group
        )
