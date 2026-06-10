"""
Abstention *selectors* under a common interface, for baseline comparison.

Every selector turns calibration (scores, losses) + a target (alpha, delta) into
an accept rule  accept(scores) -> bool mask.  This isolates the *thresholding /
risk-control logic* from the *uncertainty score*, so the same score can be fed to
every method for a fair comparison.

Methods
-------
FullCoverage        : answer everything (no abstention)            [lower bound]
RandomAbstention    : abstain at a matched coverage, but at random [score-value ablation]
EmpiricalQuantile   : largest lambda with empirical selective risk <= alpha
                      on calibration -- the natural "plug-in" competitor, NO
                      finite-sample guarantee.
SplitConformal      : abstain on the top-alpha fraction by score (marginal
                      conformal nonconformity quantile). Controls abstention
                      rate, not selective risk.
LearnThenTest (ours): Hoeffding-Bentkus + fixed-sequence testing. Certifies
                      P[selective_risk <= alpha] >= 1 - delta. Bound is
                      configurable ('hb'|'hoeffding'|'bentkus') for ablation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from selective_decision.abstention import SelectiveRiskController


class Selector:
    name = "base"

    def fit(self, calib_scores, calib_losses, alpha, delta):  # -> self
        raise NotImplementedError

    def accept(self, scores) -> np.ndarray:
        return np.asarray(scores) <= self.threshold

    @property
    def certified(self) -> bool:
        return getattr(self, "_certified", False)


class FullCoverage(Selector):
    name = "FullCoverage"

    def fit(self, calib_scores, calib_losses, alpha, delta):
        self.threshold = float("inf")
        self._certified = False
        return self


class EmpiricalQuantile(Selector):
    """Plug-in: pick the largest threshold whose EMPIRICAL selective risk on the
    calibration set is <= alpha. Targets the mean, so it violates ~half the time."""

    name = "EmpiricalQuantile"

    def fit(self, calib_scores, calib_losses, alpha, delta, n_grid=200):
        s = np.asarray(calib_scores, float)
        l = np.asarray(calib_losses, float)
        grid = np.linspace(s.max(), s.min(), n_grid)
        self.threshold = float(s.min() - 1.0)  # accept nothing if none qualify
        for lam in grid:
            acc = s <= lam
            if acc.sum() > 0 and l[acc].mean() <= alpha:
                self.threshold = float(lam)
                break
        self._certified = False
        return self


class SplitConformal(Selector):
    """Vanilla conformal nonconformity-quantile rule: abstain on the most
    uncertain ~alpha fraction (finite-sample marginal level)."""

    name = "SplitConformal"

    def fit(self, calib_scores, calib_losses, alpha, delta):
        s = np.asarray(calib_scores, float)
        n = len(s)
        # conformal quantile level with finite-sample correction
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        self.threshold = float(np.quantile(s, level, method="higher"))
        self._certified = False
        return self


class RandomAbstention(Selector):
    """Abstain at a *matched coverage* but choosing cases at random. Included to
    show the uncertainty score adds value beyond merely answering fewer cases."""

    name = "RandomAbstention"

    def __init__(self, target_coverage: float, seed: int = 0):
        self.target_coverage = float(np.clip(target_coverage, 0.0, 1.0))
        self.rng = np.random.default_rng(seed)

    def fit(self, calib_scores, calib_losses, alpha, delta):
        self.threshold = float("inf")  # unused
        self._certified = False
        return self

    def accept(self, scores) -> np.ndarray:
        n = len(np.asarray(scores))
        return self.rng.random(n) < self.target_coverage


class LearnThenTest(Selector):
    """Our method. Distribution-free selective-risk control via HB + LtT."""

    def __init__(self, bound: str = "hb"):
        self.bound = bound
        self.name = "LtT" if bound == "hb" else f"LtT[{bound}]"

    def fit(self, calib_scores, calib_losses, alpha, delta):
        ctrl = SelectiveRiskController(alpha=alpha, delta=delta, bound=self.bound)
        self.policy = ctrl.calibrate(np.asarray(calib_scores), np.asarray(calib_losses))
        self.threshold = self.policy.threshold
        self._certified = self.policy.certified
        return self


def default_baselines():
    """The standard comparison set (RandomAbstention is added per-trial with a
    matched coverage, so it is not included here)."""
    return [
        FullCoverage(),
        SplitConformal(),
        EmpiricalQuantile(),
        LearnThenTest(bound="hb"),
    ]
