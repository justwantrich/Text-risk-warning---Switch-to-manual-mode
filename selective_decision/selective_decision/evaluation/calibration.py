"""
Calibration diagnostics.

Selective abstention is only trustworthy if the underlying uncertainty estimates
are themselves calibrated. We reuse two mature libraries and degrade gracefully
if neither is installed:

  * netcal (EFS-OpenSource/calibration-framework) — ECE, MCE, reliability,
    plus regression-uncertainty calibration. https://github.com/EFS-OpenSource/calibration-framework
  * uncertainty-toolbox (uncertainty-toolbox/uncertainty-toolbox) — sharpness,
    miscalibration area, calibration curves for regression.

This module is intentionally a thin facade: it standardises the call signatures
so the pipeline can log calibration alongside risk-coverage.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def regression_calibration_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray
) -> Dict[str, float]:
    """Calibration metrics for a Gaussian-style predictive distribution.

    Tries uncertainty-toolbox first, then netcal, then a numpy fallback.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std = np.asarray(y_std, dtype=float)

    try:
        import uncertainty_toolbox as uct  # type: ignore

        m = uct.metrics_calibration(y_pred, y_std, y_true)
        return {
            "miscalibration_area": float(m["miscal_area"]),
            "rms_calibration_error": float(m["rms_cal"]),
            "mean_abs_calibration_error": float(m["ma_cal"]),
        }
    except Exception:
        pass

    try:
        from netcal.metrics import QuantileCalibration  # type: ignore

        qce = QuantileCalibration()
        score = float(qce.measure((y_pred, y_std), y_true))
        return {"netcal_quantile_calibration_error": score}
    except Exception:
        pass

    # numpy fallback: empirical coverage of central z-intervals
    out = {}
    for q in (0.5, 0.8, 0.9, 0.95):
        from scipy.stats import norm

        z = norm.ppf(0.5 + q / 2)
        inside = np.abs(y_true - y_pred) <= z * np.maximum(y_std, 1e-9)
        out[f"empirical_coverage@{q:.2f}"] = float(inside.mean())
    return out


def expected_calibration_error(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15
) -> float:
    """Classic ECE for classification-style confidences (netcal if available)."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    try:
        from netcal.metrics import ECE  # type: ignore

        return float(ECE(bins=n_bins).measure(confidences, correct.astype(int)))
    except Exception:
        pass
    # fallback
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        m = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if m.any():
            acc = correct[m].mean()
            conf = confidences[m].mean()
            ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)
