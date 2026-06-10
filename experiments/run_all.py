"""
Reproduce the full experimental section.

Runs the validity/baseline comparison and all ablations on each dataset and
writes every table (.csv) and figure (.png) into results/.

Run:
    python -m experiments.run_all                  # synthetic + diabetes
    python -m experiments.run_all --datasets synthetic diabetes california
    python -m experiments.run_all --quick          # fewer trials, fast smoke test
"""

from __future__ import annotations

import argparse
import time

from . import run_ablations, run_validity


def main(datasets, alpha, delta, n_calib, n_trials):
    t0 = time.time()
    for ds in datasets:
        print("\n" + "=" * 70 + f"\nDATASET: {ds}\n" + "=" * 70)
        run_validity.main(ds, alpha, delta, n_calib, n_trials)
        run_ablations.main(ds, alpha, delta, n_calib, n_trials)
    print(f"\nALL DONE in {time.time() - t0:.1f}s. See experiments/results/.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["synthetic", "diabetes"])
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--n_calib", type=int, default=1000)
    p.add_argument("--n_trials", type=int, default=200)
    p.add_argument("--quick", action="store_true", help="fast smoke test")
    a = p.parse_args()
    if a.quick:
        a.n_trials = 40
        a.n_calib = 500
    main(a.datasets, a.alpha, a.delta, a.n_calib, a.n_trials)
