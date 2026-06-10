"""
Experiment 1 (headline): VALIDITY & EFFICIENCY vs baselines.

Question: across many random calibration/test splits, does each method keep the
realized selective risk <= alpha at least (1 - delta) of the time, and at what
coverage? A valid risk-control method must have violation rate <= delta.

Outputs (results/):
  validity_<dataset>.csv          per-method validity/efficiency table
  risk_coverage_<dataset>.png     risk-coverage curves by uncertainty score
  validity_<dataset>.png          violation-rate vs coverage bar chart

Run:  python -m experiments.run_validity --dataset synthetic
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .baselines import EmpiricalQuantile, FullCoverage, LearnThenTest, SplitConformal
from .harness import build_eval_pool, run_trials
from .metrics import summarize_trials
from . import plotting

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def main(dataset="synthetic", alpha=0.10, delta=0.05, n_calib=1000, n_trials=200, seed=0):
    os.makedirs(RESULTS, exist_ok=True)
    print(f"[validity] dataset={dataset} alpha={alpha} delta={delta} "
          f"n_calib={n_calib} n_trials={n_trials}")

    pool = build_eval_pool(dataset=dataset, seed=seed)
    print(f"  pool size={pool.size}  baseline risk={pool.baseline_risk:.3f}  "
          f"tol={pool.tol:.3f}")
    print("  AURC by uncertainty score (lower=better ranking):")
    for m, a in sorted(pool.aurc_by_method.items(), key=lambda kv: kv[1]):
        print(f"    {m:18s} {a:.4f}")
    # Use the recommended difficulty-normalized conformal score for the selector
    # comparison (deterministic; the score ablation separately reports all scores).
    chosen = "crepes_normalized" if "crepes_normalized" in pool.scores else pool.best_method
    print(f"  -> using score for selector comparison: {chosen}")

    # risk-coverage curves across all score methods (uses full pool)
    plotting.risk_coverage_curves(
        pool.scores, pool.losses,
        os.path.join(RESULTS, f"risk_coverage_{dataset}.png"),
        alpha=alpha, title=f"Risk-coverage by uncertainty score ({dataset})",
    )

    scores = pool.scores[chosen]

    def selector_factory():
        return [FullCoverage(), SplitConformal(), EmpiricalQuantile(), LearnThenTest("hb")]

    results = run_trials(
        scores, pool.losses, selector_factory,
        alpha=alpha, delta=delta, n_calib=n_calib, n_trials=n_trials,
    )
    rows = summarize_trials(results, alpha, delta)
    df = pd.DataFrame(rows)
    # order for readability
    order = ["FullCoverage", "RandomAbstention", "SplitConformal",
             "EmpiricalQuantile", "LtT"]
    df["__o"] = df["method"].apply(lambda m: order.index(m) if m in order else 99)
    df = df.sort_values("__o").drop(columns="__o").reset_index(drop=True)

    csv = os.path.join(RESULTS, f"validity_{dataset}.csv")
    df.to_csv(csv, index=False)
    print("\n" + df.to_string(index=False))
    print(f"\n  saved -> {csv}")

    plotting.violation_bar(
        df.to_dict("records"), alpha, delta,
        os.path.join(RESULTS, f"validity_{dataset}.png"),
        title=f"Validity vs efficiency ({dataset}, alpha={alpha}, delta={delta})",
    )
    print(f"  saved -> {os.path.join(RESULTS, f'validity_{dataset}.png')}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--n_calib", type=int, default=1000)
    p.add_argument("--n_trials", type=int, default=200)
    a = p.parse_args()
    main(a.dataset, a.alpha, a.delta, a.n_calib, a.n_trials)
