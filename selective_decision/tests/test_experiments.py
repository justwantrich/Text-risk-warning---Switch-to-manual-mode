"""
Fast smoke + correctness tests for the experiment harness.

Asserts the *paper's core claim* on a small synthetic run: LtT is valid
(violation <= delta + slack) while the empirical-quantile plug-in is not, and
that an uninformative score cannot beat an informative one on AURC.
"""

import numpy as np
import pytest

pytest.importorskip("pandas")

from experiments.baselines import EmpiricalQuantile, FullCoverage, LearnThenTest
from experiments.harness import build_eval_pool, run_trials
from experiments.metrics import aurc, summarize_trials


def _rows(results, alpha, delta):
    return {r["method"]: r for r in summarize_trials(results, alpha, delta)}


def test_ltt_valid_plugin_invalid_on_synthetic():
    pool = build_eval_pool("synthetic", seed=0)
    scores = pool.scores["crepes_normalized"]
    alpha, delta = 0.10, 0.05

    def factory():
        return [FullCoverage(), EmpiricalQuantile(), LearnThenTest("hb")]

    res = run_trials(scores, pool.losses, factory, alpha, delta,
                     n_calib=1000, n_trials=60, add_random_matched=False)
    rows = _rows(res, alpha, delta)

    # Our method controls risk with high probability.
    assert rows["LtT"]["violation_rate"] <= delta + 0.05
    # Full coverage cannot (baseline risk well above alpha).
    assert rows["FullCoverage"]["violation_rate"] > 0.5
    # The plug-in baseline violates far more often than delta.
    assert rows["EmpiricalQuantile"]["violation_rate"] > delta


def test_score_ablation_orders_as_expected():
    pool = build_eval_pool("synthetic", seed=0)
    # constant-width split-conformal must not beat the difficulty-aware score
    assert pool.aurc_by_method["crepes_normalized"] < pool.aurc_by_method["mapie_split"]


def test_aurc_random_vs_perfect_score():
    rng = np.random.default_rng(0)
    n = 2000
    losses = (rng.random(n) < 0.3).astype(float)
    perfect = losses + rng.normal(0, 1e-3, n)   # score ~ loss -> low AURC
    random_score = rng.random(n)                # uninformative -> ~ base rate
    assert aurc(perfect, losses) < aurc(random_score, losses)
