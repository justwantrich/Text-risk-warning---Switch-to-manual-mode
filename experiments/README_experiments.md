# Experiments (publication section)

Reproducible baselines, ablations, and the validity study for the calibrated
selective-abstention framework. Everything writes tables (`.csv`) and figures
(`.png`) to `results/`.

```bash
pip install -r ../requirements.txt
python -m experiments.run_all                      # synthetic + diabetes (offline)
python -m experiments.run_all --datasets synthetic california   # + real 20k set
python -m experiments.run_all --quick              # fast smoke test
# or individually:
python -m experiments.run_validity  --dataset synthetic
python -m experiments.run_ablations --dataset synthetic
```

Runtime: synthetic full run (200 trials) ≈ 1–2 min on a laptop CPU. No GPU.

## Design

The conformal / Learn-then-Test guarantee concerns exchangeability of
**calibration vs test** data conditional on the trained scorer. We therefore
**train the scorers once** on a held-out pool, then **Monte-Carlo over random
calibration/test splits** (200 trials) — the standard way to estimate the
empirical risk-violation rate (Vovk; Angelopoulos & Bates). Every selector sees
the *same* uncertainty score, so the comparison isolates the thresholding logic.

## Metrics (`metrics.py`)

- **Validity** — `violation_rate = P[ realized selective risk > α ]`. A method is
  *valid* iff `violation_rate ≤ δ`. This is the headline reviewer check.
- **Efficiency** — `mean_coverage` (fraction answered) among valid methods;
  higher is better. **AURC** (area under risk-coverage curve) measures the
  ranking quality of the uncertainty *score* alone.

## Baselines (`baselines.py`)

| Method | Idea | Expected |
|---|---|---|
| `FullCoverage` | answer everything | risk = baseline ≫ α → invalid |
| `RandomAbstention` | abstain at LtT-matched coverage, but at random | invalid → isolates the *score's* value |
| `SplitConformal` | abstain on top-α fraction by score (marginal conformal quantile) | controls abstention rate, not risk → invalid |
| `EmpiricalQuantile` | largest λ with empirical selective risk ≤ α (plug-in) | targets the mean → violates ≈ 50% |
| **`LearnThenTest` (ours)** | Hoeffding–Bentkus + fixed-sequence testing | **valid: violation ≤ δ** |

## Headline result — Experiment 1 (synthetic, α=0.10, δ=0.05, n_calib=1000, 200 trials)

| method | violation_rate | valid | mean_coverage | mean_risk |
|---|---|---|---|---|
| FullCoverage | 1.000 | ✗ | 1.000 | 0.300 |
| RandomAbstention | 1.000 | ✗ | 0.238 | 0.297 |
| SplitConformal | 1.000 | ✗ | 0.901 | 0.273 |
| EmpiricalQuantile | 0.455 | ✗ | 0.378 | 0.098 |
| **LtT (ours)** | **0.030** | **✓** | 0.239 | 0.059 |

Two clean takeaways:
1. **Only LtT is valid.** The natural plug-in (`EmpiricalQuantile`) violates the
   risk target **45%** of the time because it controls the *mean* rather than
   providing a high-probability bound.
2. **The score, not the abstention, controls risk.** `RandomAbstention` at the
   *same* coverage as LtT (0.238) still has risk 0.30 and violates 100%; LtT
   reaches risk 0.059 at that coverage.

## Ablations — Experiment 2 (`run_ablations.py`)

**A. Uncertainty-score ablation (AURC, lower = better ranking)** — synthetic:

| score | AURC |
|---|---|
| learned_sigma (heteroscedastic) | 0.137 |
| crepes_normalized (difficulty-conformal) | 0.140 |
| knn_difficulty | 0.140 |
| ensemble_std | 0.239 |
| **mapie_split (constant-width)** | **0.300 ≈ random** |

→ Difficulty-aware scores are essential; vanilla split-conformal width is no
better than random ranking. This justifies the `crepes` normalized component.

**B. Concentration-bound ablation** — all valid; HB = max(coverage):

| bound | valid | mean_coverage |
|---|---|---|
| **HB (ours)** | ✓ | **0.239** |
| Hoeffding-only | ✓ | 0.222 |
| Bentkus-only | ✓ | 0.239 |

**C–E. Sweeps** (coverage rises monotonically, validity preserved throughout):

- **α (risk target):** coverage 0.065 → 0.886 as α: 0.05 → 0.30
- **δ (confidence):** coverage 0.185 → 0.294 as δ: 0.01 → 0.20
- **n_calib (sample efficiency):** coverage 0.041 → 0.300 as n: 100 → 2000

## Datasets (`datasets.py`)

- `synthetic` — heteroscedastic regression with an *observable* difficulty
  feature; lets us run hundreds of seeds with known ground truth.
- `diabetes` — sklearn built-in (offline). Small/weak-signal regime: LtT
  correctly **declines** (abstains-all) rather than over-promising — itself a
  safety-relevant, honest result.
- `california` — `fetch_california_housing` (~20k, downloads & caches);
  validity holds, coverage is more conservative (real-data HB property).

All are **public proxies** for the user's proprietary carbon / palm-oil / energy
series — swap in real data by adding a loader to `load_dataset`.

## Notes for the manuscript

- The HB bound is deliberately conservative; coverage on real data improves with
  `n_calib` and with `α` (Experiment 2C/E quantify this). A tighter
  Waudby-Smith–Ramdas betting bound is a drop-in future improvement at the
  `risk_control_pvalue` interface.
- For sequential deployment under regime shift (the realistic carbon-trading
  setting), swap the exchangeable split for the adaptive `TimeSeriesIntervalModel`
  (EnbPI/ACI); the validity harness extends directly.
