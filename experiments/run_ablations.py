"""
Experiment 2: ABLATIONS of our method's components.

A) Uncertainty-score ablation  -- AURC by score method (which signal ranks
   hard cases best). Already computed in the eval pool.
B) Concentration-bound ablation -- HB vs Hoeffding-only vs Bentkus-only:
   validity (must all be valid) and efficiency (coverage; HB should dominate).
C) Risk-target sweep (alpha)    -- coverage rises with alpha; violation stays <=delta.
D) Confidence sweep (delta)     -- coverage rises with delta (looser guarantee).
E) Calibration-size sweep (n)   -- coverage rises and stabilises with more calib data.

Outputs to results/: ablation_*.csv and ablation_*.png

Run:  python -m experiments.run_ablations --dataset synthetic
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .baselines import LearnThenTest
from .harness import build_eval_pool, run_trials
from .metrics import summarize_trials
from . import plotting

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def ablation_score(pool, dataset):
    rows = [{"score": m, "AURC": a} for m, a in
            sorted(pool.aurc_by_method.items(), key=lambda kv: kv[1])]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, f"ablation_score_{dataset}.csv"), index=False)
    print("\n[A] Uncertainty-score ablation (AURC, lower=better):")
    print(df.to_string(index=False))
    return df


def ablation_bound(pool, dataset, alpha, delta, n_calib, n_trials):
    scores = pool.scores[pool.recommended_method]

    def factory():
        return [LearnThenTest("hb"), LearnThenTest("hoeffding"), LearnThenTest("bentkus")]

    res = run_trials(scores, pool.losses, factory, alpha, delta,
                     n_calib=n_calib, n_trials=n_trials, add_random_matched=False)
    rows = summarize_trials(res, alpha, delta)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, f"ablation_bound_{dataset}.csv"), index=False)
    print("\n[B] Concentration-bound ablation:")
    print(df.to_string(index=False))
    return df


def _sweep(pool, alpha_list, delta, n_calib, n_trials, sweep_kind, fixed_alpha):
    scores = pool.scores[pool.recommended_method]
    covs, viols = [], []
    for val in alpha_list:
        a = val if sweep_kind == "alpha" else fixed_alpha
        d = val if sweep_kind == "delta" else delta
        nc = int(val) if sweep_kind == "n" else n_calib

        def factory():
            return [LearnThenTest("hb")]

        res = run_trials(scores, pool.losses, factory, a, d,
                         n_calib=nc, n_trials=n_trials, add_random_matched=False)
        row = summarize_trials(res, a, d)[0]
        covs.append(row["mean_coverage"])
        viols.append(row["violation_rate"])
    return covs, viols


def ablation_sweeps(pool, dataset, alpha, delta, n_calib, n_trials):
    # C) alpha sweep
    alphas = [0.05, 0.10, 0.15, 0.20, 0.30]
    cov_a, vio_a = _sweep(pool, alphas, delta, n_calib, n_trials, "alpha", alpha)
    pd.DataFrame({"alpha": alphas, "mean_coverage": cov_a, "violation_rate": vio_a}
                 ).to_csv(os.path.join(RESULTS, f"ablation_alpha_{dataset}.csv"), index=False)
    plotting.sweep_line(alphas, {"coverage": cov_a}, "risk target alpha",
                        "mean coverage", os.path.join(RESULTS, f"ablation_alpha_{dataset}.png"),
                        title=f"Coverage vs alpha ({dataset})")
    print("\n[C] alpha sweep:", dict(zip(alphas, [round(c, 3) for c in cov_a])))

    # D) delta sweep
    deltas = [0.01, 0.05, 0.10, 0.20]
    cov_d, vio_d = _sweep(pool, deltas, delta, n_calib, n_trials, "delta", alpha)
    pd.DataFrame({"delta": deltas, "mean_coverage": cov_d, "violation_rate": vio_d}
                 ).to_csv(os.path.join(RESULTS, f"ablation_delta_{dataset}.csv"), index=False)
    plotting.sweep_line(deltas, {"coverage": cov_d}, "confidence parameter delta",
                        "mean coverage", os.path.join(RESULTS, f"ablation_delta_{dataset}.png"),
                        title=f"Coverage vs delta ({dataset})")
    print("[D] delta sweep:", dict(zip(deltas, [round(c, 3) for c in cov_d])))

    # E) calibration-size sweep. Use a pool-size-relative grid so the sweep is
    # never empty on small datasets (keep >=50 test points).
    cap = max(60, pool.size - 50)
    ncals = sorted({n for n in [100, 250, 500, 1000, 2000] if n <= cap}
                   | {int(0.2 * pool.size), int(0.4 * pool.size), int(0.6 * pool.size)})
    ncals = [n for n in ncals if 50 <= n <= cap]
    cov_n, vio_n = _sweep(pool, ncals, delta, n_calib, n_trials, "n", alpha)
    pd.DataFrame({"n_calib": ncals, "mean_coverage": cov_n, "violation_rate": vio_n}
                 ).to_csv(os.path.join(RESULTS, f"ablation_ncalib_{dataset}.csv"), index=False)
    plotting.sweep_line(ncals, {"coverage": cov_n, "violation_rate": vio_n},
                        "calibration set size", "value",
                        os.path.join(RESULTS, f"ablation_ncalib_{dataset}.png"),
                        title=f"Coverage & violation vs n_calib ({dataset})",
                        hline=delta, hline_label=f"delta={delta}")
    print("[E] n_calib sweep:", dict(zip(ncals, [round(c, 3) for c in cov_n])))


def main(dataset="synthetic", alpha=0.10, delta=0.05, n_calib=1000, n_trials=200, seed=0):
    os.makedirs(RESULTS, exist_ok=True)
    pool = build_eval_pool(dataset=dataset, seed=seed)
    print(f"[ablations] dataset={dataset} pool={pool.size} "
          f"baseline_risk={pool.baseline_risk:.3f}")
    ablation_score(pool, dataset)
    ablation_bound(pool, dataset, alpha, delta, n_calib, n_trials)
    ablation_sweeps(pool, dataset, alpha, delta, n_calib, n_trials)
    print(f"\n  all ablation tables/plots saved to {RESULTS}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--n_calib", type=int, default=1000)
    p.add_argument("--n_trials", type=int, default=200)
    a = p.parse_args()
    main(a.dataset, a.alpha, a.delta, a.n_calib, a.n_trials)
