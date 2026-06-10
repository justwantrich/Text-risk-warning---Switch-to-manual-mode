"""
Experiment harness: build an evaluation pool once, then resample many
calibration/test splits to estimate validity and efficiency.

Why resample splits (instead of retraining per seed)? The conformal / LtT
guarantee is a statement about exchangeability of the *calibration and test*
data conditional on the fitted scorer. The correct, standard way to test it is to
fix the trained scorer and Monte-Carlo over random calibration/test partitions of
a held-out pool (Vovk; Angelopoulos & Bates). This is also what makes hundreds of
trials computationally cheap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from .baselines import RandomAbstention, Selector
from .datasets import build_score_bank, load_dataset, tolerance_for_baseline_risk
from .metrics import TrialResult, aurc, coverage, realized_selective_risk


@dataclass
class EvalPool:
    scores: Dict[str, np.ndarray]   # method -> (N,) scores over the pool
    losses: np.ndarray              # (N,) 0/1 loss over the pool
    tol: float
    baseline_risk: float
    aurc_by_method: Dict[str, float]

    @property
    def size(self) -> int:
        return len(self.losses)

    @property
    def best_method(self) -> str:
        return min(self.aurc_by_method, key=self.aurc_by_method.get)

    @property
    def recommended_method(self) -> str:
        """The score we advocate (difficulty-normalized conformal), with fallback."""
        if "crepes_normalized" in self.aurc_by_method:
            return "crepes_normalized"
        return self.best_method


def build_eval_pool(
    dataset: str = "synthetic",
    seed: int = 0,
    train_frac: float = 0.5,
    target_baseline_risk: float = 0.30,
) -> EvalPool:
    """Train scorers once; produce (scores, losses) over a held-out pool."""
    X, y = load_dataset(dataset, seed=seed)
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(train_frac * n)
    idx_train = perm[:n_tr]
    idx_pool = perm[n_tr:]

    # we conformalize crepes/mapie inside build_score_bank using part of idx_train;
    # the pool acts as both "calib source" and "test source" for the trials.
    half = len(idx_pool) // 2
    idx_calib_src = idx_pool[:half]   # used to fit scorers' nonconformity (calib)
    idx_test_src = idx_pool[half:]

    bank = build_score_bank(
        X, y, idx_train, idx_calib_src, idx_test_src, seed=seed
    )

    # Concatenate the two pool halves into one big pool of aligned scores + preds.
    preds = np.concatenate([bank.pred_calib, bank.pred_test])
    y_pool = np.concatenate([y[idx_calib_src], y[idx_test_src]])
    tol = tolerance_for_baseline_risk(y_pool, preds, target_baseline_risk)
    losses = (np.abs(y_pool - preds) > tol).astype(float)

    scores = {
        m: np.concatenate([bank.scores_calib[m], bank.scores_test[m]])
        for m in bank.methods
    }
    aurc_by_method = {m: aurc(scores[m], losses) for m in scores}

    return EvalPool(
        scores=scores,
        losses=losses,
        tol=tol,
        baseline_risk=float(losses.mean()),
        aurc_by_method=aurc_by_method,
    )


def run_trials(
    pool_scores: np.ndarray,
    pool_losses: np.ndarray,
    selector_factory: Callable[[], List[Selector]],
    alpha: float,
    delta: float,
    n_calib: int = 500,
    n_trials: int = 200,
    seed0: int = 1000,
    add_random_matched: bool = True,
) -> List[TrialResult]:
    """Monte-Carlo over random calib/test splits of the pool.

    ``selector_factory`` returns a FRESH list of selectors each call (selectors
    are stateful after .fit). RandomAbstention is appended per trial with a
    coverage matched to the LtT selector, if present.
    """
    pool_scores = np.asarray(pool_scores, float)
    pool_losses = np.asarray(pool_losses, float)
    N = len(pool_scores)
    # Keep at least ~50 test points; clamp calibration size for small datasets.
    n_calib = int(min(n_calib, max(50, N - 50)))
    results: List[TrialResult] = []

    for t in range(n_trials):
        rng = np.random.default_rng(seed0 + t)
        perm = rng.permutation(N)
        ci, ti = perm[:n_calib], perm[n_calib:]
        cs, cl = pool_scores[ci], pool_losses[ci]
        ts, tl = pool_scores[ti], pool_losses[ti]

        selectors = selector_factory()
        ltt_cov = None
        for sel in selectors:
            sel.fit(cs, cl, alpha, delta)
            acc = sel.accept(ts)
            cov = coverage(acc)
            results.append(
                TrialResult(
                    method=sel.name,
                    realized_risk=realized_selective_risk(tl, acc),
                    coverage=cov,
                    certified=sel.certified,
                )
            )
            if sel.name == "LtT":
                ltt_cov = cov

        if add_random_matched and ltt_cov is not None:
            rsel = RandomAbstention(target_coverage=ltt_cov, seed=seed0 + t)
            rsel.fit(cs, cl, alpha, delta)
            acc = rsel.accept(ts)
            results.append(
                TrialResult(
                    method="RandomAbstention",
                    realized_risk=realized_selective_risk(tl, acc),
                    coverage=coverage(acc),
                    certified=False,
                )
            )

    return results
