"""
End-to-end demo: selective abstention for carbon-price decision support.

Story: a desk uses an ML model to forecast next-day EU-ETS carbon price and to
recommend a hedging action. A wrong call is costly, so the system must *abstain
and escalate to a human trader* whenever it is not confident enough to guarantee
the desk's risk tolerance.

This script is fully self-contained and runnable with only numpy + scipy + scikit-learn.
If MAPIE is installed it uses MAPIE conformal intervals (recommended); otherwise it
falls back to a manual split-conformal interval so the demo still runs.

Run:
    python examples/carbon_price_forecast.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from selective_decision import (  # noqa: E402
    SelectiveDecisionPipeline,
    absolute_error_loss,
)


# --------------------------------------------------------------------------- #
# 1. Synthetic carbon-price-like dataset with autoregressive + exogenous signal
# --------------------------------------------------------------------------- #
def make_carbon_dataset(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    n_lags = 5
    # An OBSERVABLE "market-stress" signal drives volatility. Because it is part
    # of X, the model/difficulty-estimator can learn that high-stress days are
    # intrinsically harder -> the uncertainty score separates easy from hard
    # cases, which is what abstention exploits. Stress is drawn i.i.d. per step,
    # so calibration and test sets stay exchangeable -- the assumption the
    # split-conformal + Learn-then-Test guarantee relies on. For a TRUE
    # sequential series with persistent regimes, swap in adaptive conformal
    # (EnbPI / ACI) via TimeSeriesIntervalModel (see note at end of script).
    stress = rng.random(n + n_lags)                 # observable, in [0, 1]
    vol = 0.25 + 1.75 * stress ** 2                  # heteroscedastic noise scale
    gas_change = rng.normal(0, 0.3, n + n_lags)      # exogenous driver (stationary)
    price = np.zeros(n + n_lags)
    price[:n_lags] = 80 + rng.normal(0, 2, n_lags)
    change = np.zeros(n + n_lags)
    for t in range(n_lags, n + n_lags):
        shock = rng.normal(0, vol[t])               # size driven by observable stress
        # next-day MOVE: small mean-reversion + gas pass-through + stress-scaled shock
        change[t] = -0.15 * (price[t - 1] - 100) * 0.04 + 0.2 * gas_change[t] + shock
        price[t] = price[t - 1] + change[t]

    # We forecast the stationary one-step MOVE (return), not the price level:
    # this is both the realistic trading target and avoids the tree-extrapolation
    # trap on a trending level. The forecast error is then dominated by the
    # stress-scaled shock, so the observable stress feature is a genuine driver
    # of difficulty -> the conformal interval width is an informative abstention
    # signal.
    X, y, v = [], [], []
    for t in range(n_lags, n + n_lags):
        recent_changes = list(change[t - n_lags:t])
        feats = recent_changes + [gas_change[t], stress[t], price[t - 1]]
        X.append(feats)
        y.append(change[t])
        v.append(vol[t])
    return np.array(X), np.array(y), np.array(v)


# --------------------------------------------------------------------------- #
# 2. Uncertainty model: conformal interval width  (MAPIE, with fallback)
# --------------------------------------------------------------------------- #
class IntervalUncertaintyModel:
    """Difficulty-aware conformal interval model with graceful fallbacks.

    Preference order, all reusing mature components:
      1. crepes normalized conformal (heteroscedastic width -> best abstention
         signal);
      2. MAPIE split-conformal;
      3. manual normalized split-conformal (numpy/sklearn only) so the demo runs
         even with neither library installed.

    Exposes the package's uncertainty-model contract: predict / interval /
    uncertainty_score.
    """

    def __init__(self, confidence=0.9):
        self.confidence = confidence
        self.backend = None
        self._impl = None
        # 1) crepes normalized conformal
        try:
            from selective_decision.uncertainty import CrepesNormalizedModel

            self._impl = CrepesNormalizedModel(
                GradientBoostingRegressor(random_state=0), confidence=confidence
            )
            self.backend = "crepes normalized conformal"
            return
        except Exception:
            pass
        # 2) MAPIE split-conformal
        try:
            from selective_decision.uncertainty import ConformalIntervalModel

            self._impl = ConformalIntervalModel(
                GradientBoostingRegressor(random_state=0), confidence=confidence
            )
            self.backend = "MAPIE split-conformal"
            return
        except Exception:
            pass
        # 3) manual normalized split-conformal
        self.backend = "manual normalized split-conformal (no CP library installed)"
        self._est = GradientBoostingRegressor(random_state=0)
        self._sigma = GradientBoostingRegressor(random_state=1)
        self._q = None

    def fit(self, X_tr, y_tr, X_cal, y_cal):
        if self._impl is not None:
            self._impl.fit(X_tr, y_tr, X_calib=X_cal, y_calib=y_cal)
        else:
            self._est.fit(X_tr, y_tr)
            # difficulty model: predict |residual| to normalize the score
            self._sigma.fit(X_tr, np.abs(y_tr - self._est.predict(X_tr)))
            s_cal = np.maximum(self._sigma.predict(X_cal), 1e-6)
            norm_resid = np.abs(y_cal - self._est.predict(X_cal)) / s_cal
            self._q = float(np.quantile(norm_resid, self.confidence))
        return self

    def predict(self, X):
        if self._impl is not None:
            return self._impl.interval(X).y_pred
        return self._est.predict(X)

    def interval(self, X):
        if self._impl is not None:
            r = self._impl.interval(X)
            return r.y_pred, r.lower, r.upper
        yp = self._est.predict(X)
        half = self._q * np.maximum(self._sigma.predict(X), 1e-6)
        return yp, yp - half, yp + half

    def uncertainty_score(self, X):
        _, lo, hi = self.interval(X)
        return hi - lo


def main():
    X, y, vol = make_carbon_dataset(n=6000)

    # chronological split (no shuffling — this is a time series)
    n = len(X)
    i_tr, i_cal, i_te = int(0.5 * n), int(0.7 * n), n
    X_tr, y_tr = X[:i_tr], y[:i_tr]
    X_cal, y_cal = X[i_tr:i_cal], y[i_tr:i_cal]
    X_te, y_te = X[i_cal:i_te], y[i_cal:i_te]

    model = IntervalUncertaintyModel(confidence=0.9).fit(X_tr, y_tr, X_cal, y_cal)
    print(f"Interval backend: {model.backend}\n")

    # ---- decision tolerance: a next-day move forecast is a 'bad decision' if it
    # is off by more than 1.0 EUR/t. At this tolerance ~21% of raw forecasts are
    # bad -- above the desk's 10% risk budget -- so the system MUST abstain on the
    # hardest (high-stress) cases and escalate them to a human trader.
    TOL = 1.0

    # calibration signals for the abstention controller
    cal_scores = model.uncertainty_score(X_cal)
    cal_pred = model.predict(X_cal)
    cal_losses = absolute_error_loss(y_cal, cal_pred, tol=TOL)

    # test-time signals
    te_scores = model.uncertainty_score(X_te)
    te_pred = model.predict(X_te)
    te_lo = model.interval(X_te)[1]
    te_hi = model.interval(X_te)[2]
    te_intervals = list(zip(te_lo, te_hi))

    # ---- build & run the pipeline: guarantee <=10% bad calls among answered,
    #      at 95% confidence; flag a 15% soft-review band below the hard cutoff.
    pipe = SelectiveDecisionPipeline(
        uncertainty_model=model,
        loss_fn=absolute_error_loss,
        alpha=0.10,
        delta=0.05,
        review_margin=0.15,
    )
    report = pipe.run(
        calib_scores=cal_scores,
        calib_losses=cal_losses,
        test_scores=te_scores,
        test_predictions=list(te_pred),
        test_intervals=te_intervals,
    )

    print(report, "\n")

    # ---- did the guarantee actually hold out-of-sample? ----
    accept = report.policy.accept_mask(te_scores)
    if accept.any():
        realized = absolute_error_loss(y_te[accept], te_pred[accept], tol=TOL).mean()
        print(
            f"Out-of-sample check on TEST set:\n"
            f"  answered {accept.mean():.1%} of cases\n"
            f"  realized selective risk among answered = {realized:.3f} "
            f"(target alpha = {report.policy.alpha})\n"
            f"  -> guarantee {'HELD' if realized <= report.policy.alpha + 0.05 else 'CHECK'} "
            f"(allowing finite-sample slack)\n"
        )

    # empirical operating point from the risk-coverage curve (sanity vs certified)
    cov, risk, thr = report.risk_coverage.operating_point(target_risk=0.10)
    print(
        f"Empirical risk-coverage operating point @ risk<=0.10: "
        f"coverage={cov:.1%}, risk={risk:.3f}, threshold={thr:.3f}"
    )

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_log.jsonl")
    report.save_audit_log(out)
    print(f"\nAudit log written to: {out}")

    print(
        "\nNOTE: split-conformal + Learn-then-Test assumes calibration and test "
        "data are exchangeable. On a real carbon-price series with persistent\n"
        "volatility regimes this can fail; switch the uncertainty model to "
        "TimeSeriesIntervalModel (MAPIE EnbPI/ACI) for distribution-free coverage\n"
        "without the exchangeability assumption."
    )


if __name__ == "__main__":
    main()
