"""
Datasets and the uncertainty-score bank.

Datasets
--------
synthetic : controllable heteroscedastic regression where difficulty is an
            OBSERVABLE feature -- lets us run hundreds of seeds for the validity
            experiment and know the ground-truth hard cases.
diabetes  : sklearn built-in (offline), 442 real samples.
california : sklearn fetch_california_housing (downloads & caches ~20k samples);
            falls back to synthetic if offline.

All are public proxies for the user's proprietary carbon / palm-oil / energy
series. To plug in real data, add a loader returning (X, y) and register it.

Score bank
----------
For the *uncertainty-score ablation* we compute several scores over the SAME
point predictions (so the loss is identical and only the ranking changes):

  crepes_normalized : difficulty-scaled conformal interval width  (recommended)
  mapie_split       : split-conformal interval width (near-constant)
  learned_sigma     : GBR trained to predict |residual| (heteroscedastic, non-conformal)
  knn_difficulty    : raw k-NN difficulty estimate (crepes), no conformal scaling
  ensemble_std      : std of an ensemble of GBRs (epistemic-flavoured)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
def make_synthetic(n=6000, seed=0) -> Tuple[np.ndarray, np.ndarray]:
    """Heteroscedastic regression; noise scale driven by an observable feature."""
    rng = np.random.default_rng(seed)
    d = 6
    X = rng.normal(0, 1, (n, d))
    stress = 1.0 / (1.0 + np.exp(-X[:, 0]))          # observable difficulty in (0,1)
    signal = 2.0 * X[:, 1] - 1.5 * X[:, 2] + 0.5 * X[:, 3] * X[:, 4]
    noise_scale = 0.2 + 2.5 * stress ** 2             # heteroscedastic
    y = signal + rng.normal(0, 1, n) * noise_scale
    # expose stress as the last feature so a model can learn difficulty
    X = np.column_stack([X, stress])
    return X, y


def load_dataset(name: str, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    if name == "synthetic":
        return make_synthetic(seed=seed)
    if name == "diabetes":
        from sklearn.datasets import load_diabetes

        d = load_diabetes()
        return np.asarray(d.data), np.asarray(d.target)
    if name == "california":
        try:
            from sklearn.datasets import fetch_california_housing

            d = fetch_california_housing()
            return np.asarray(d.data), np.asarray(d.target)
        except Exception:
            print("[datasets] california unavailable (offline?) -> synthetic")
            return make_synthetic(seed=seed)
    raise ValueError(f"unknown dataset '{name}'")


# --------------------------------------------------------------------------- #
# Score bank
# --------------------------------------------------------------------------- #
@dataclass
class ScoreBank:
    pred_calib: np.ndarray
    pred_test: np.ndarray
    scores_calib: Dict[str, np.ndarray]
    scores_test: Dict[str, np.ndarray]

    @property
    def methods(self):
        return list(self.scores_calib.keys())


def _crepes_scores(base, X_tr, y_tr, X_cal2, y_cal2, X_calib, X_test, conf, k):
    from crepes import WrapRegressor
    from crepes.extras import DifficultyEstimator

    wrap = WrapRegressor(base)
    wrap.fit(X_tr, y_tr)
    resid = np.abs(y_tr - wrap.learner.predict(X_tr))
    de = DifficultyEstimator().fit(X=X_tr, residuals=resid, k=k)
    wrap.calibrate(X_cal2, y_cal2, de=de)
    w_cal = wrap.predict_int(X_calib, confidence=conf)
    w_te = wrap.predict_int(X_test, confidence=conf)
    norm_cal = (w_cal[:, 1] - w_cal[:, 0])
    norm_te = (w_te[:, 1] - w_te[:, 0])
    knn_cal = de.apply(X_calib)
    knn_te = de.apply(X_test)
    return norm_cal, norm_te, knn_cal, knn_te


def build_score_bank(
    X, y, idx_train, idx_calib, idx_test, confidence=0.9, k=25, seed=0
) -> ScoreBank:
    """Train one point model + several uncertainty scorers; return aligned scores.

    The point predictions (hence the losses) come from a single base GBR so that
    score methods differ ONLY in how they rank uncertainty.
    """
    Xtr, ytr = X[idx_train], y[idx_train]
    Xcal, ycal = X[idx_calib], y[idx_calib]
    Xte = X[idx_test]

    # base point model (shared)
    base = GradientBoostingRegressor(random_state=seed).fit(Xtr, ytr)
    pred_calib = base.predict(Xcal)
    pred_test = base.predict(Xte)

    # split the training pool for crepes conformalization
    half = len(idx_train) // 2
    Xt2, yt2 = Xtr[:half], ytr[:half]
    Xc2, yc2 = Xtr[half:], ytr[half:]

    scores_cal: Dict[str, np.ndarray] = {}
    scores_te: Dict[str, np.ndarray] = {}

    # 1+4) crepes normalized width and raw knn difficulty
    try:
        norm_cal, norm_te, knn_cal, knn_te = _crepes_scores(
            GradientBoostingRegressor(random_state=seed),
            Xt2, yt2, Xc2, yc2, Xcal, Xte, confidence, k,
        )
        scores_cal["crepes_normalized"] = norm_cal
        scores_te["crepes_normalized"] = norm_te
        scores_cal["knn_difficulty"] = knn_cal
        scores_te["knn_difficulty"] = knn_te
    except Exception as exc:  # pragma: no cover
        print(f"[scorebank] crepes scores unavailable: {exc}")

    # 2) MAPIE split-conformal width
    try:
        from selective_decision.uncertainty import ConformalIntervalModel

        m = ConformalIntervalModel(
            GradientBoostingRegressor(random_state=seed), confidence=confidence
        )
        m.fit(Xt2, yt2, X_calib=Xc2, y_calib=yc2)
        scores_cal["mapie_split"] = m.uncertainty_score(Xcal)
        scores_te["mapie_split"] = m.uncertainty_score(Xte)
    except Exception as exc:  # pragma: no cover
        print(f"[scorebank] mapie scores unavailable: {exc}")

    # 3) learned |residual| sigma (heteroscedastic, non-conformal)
    sigma = GradientBoostingRegressor(random_state=seed + 1)
    sigma.fit(Xtr, np.abs(ytr - base.predict(Xtr)))
    scores_cal["learned_sigma"] = np.maximum(sigma.predict(Xcal), 0)
    scores_te["learned_sigma"] = np.maximum(sigma.predict(Xte), 0)

    # 5) ensemble std (epistemic-flavoured)
    rng = np.random.default_rng(seed)
    preds_cal, preds_te = [], []
    for b in range(8):
        sub = rng.choice(len(Xtr), size=len(Xtr), replace=True)
        gb = GradientBoostingRegressor(
            random_state=seed + 10 + b, subsample=0.7, max_depth=3
        ).fit(Xtr[sub], ytr[sub])
        preds_cal.append(gb.predict(Xcal))
        preds_te.append(gb.predict(Xte))
    scores_cal["ensemble_std"] = np.std(preds_cal, axis=0)
    scores_te["ensemble_std"] = np.std(preds_te, axis=0)

    return ScoreBank(pred_calib, pred_test, scores_cal, scores_te)


def tolerance_for_baseline_risk(
    y_true, y_pred, target_baseline_risk: float = 0.30
) -> float:
    """Choose the 0/1-loss tolerance so the *unfiltered* error rate equals
    target_baseline_risk. Keeps experiments comparable across datasets and makes
    abstention meaningful (alpha < baseline risk)."""
    resid = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return float(np.quantile(resid, 1.0 - target_baseline_risk))
