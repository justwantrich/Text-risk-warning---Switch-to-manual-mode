"""
Uncertainty scores for regression / forecasting decisions.

We do not hand-roll conformal prediction. We wrap MAPIE
(scikit-learn-contrib/MAPIE, https://github.com/scikit-learn-contrib/MAPIE),
the most mature distribution-free UQ library, and expose a uniform interface:

    fit(X_train, y_train)         -> trains the underlying point model + CP calib
    interval(X)                   -> (y_pred, lower, upper) prediction intervals
    uncertainty_score(X)          -> scalar 'how uncertain' per row (interval width)

The *width* of a conformal prediction interval is a principled, distribution-free
per-instance uncertainty score: wide interval == the model is unsure. That score
is exactly what ``SelectiveRiskController`` consumes to decide answer vs abstain.

For time-series (carbon price, palm oil, energy, metals) MAPIE also implements
EnbPI / ACI (Gibbs & Candes adaptive conformal inference) which drop the
exchangeability assumption; see ``TimeSeriesIntervalModel`` below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# MAPIE's public API changed at v1.0. We support both to stay runnable.
def _import_mapie_regressor():
    try:  # MAPIE >= 1.0
        from mapie.regression import SplitConformalRegressor  # type: ignore
        return ("v1", SplitConformalRegressor)
    except Exception:
        pass
    try:  # MAPIE < 1.0
        from mapie.regression import MapieRegressor  # type: ignore
        return ("v0", MapieRegressor)
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "MAPIE is required for regression uncertainty. Install with "
            "`pip install MAPIE`."
        ) from exc


@dataclass
class IntervalResult:
    y_pred: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @property
    def width(self) -> np.ndarray:
        return self.upper - self.lower


class ConformalIntervalModel:
    """
    Split-conformal prediction intervals around any sklearn-style regressor.

    The interval width is returned as the per-instance uncertainty score.

    Parameters
    ----------
    estimator : sklearn regressor
        Any object with .fit/.predict (GradientBoosting, RandomForest, a wrapped
        LightGBM, an sklearn-API neural net, ...). We reuse, not reinvent.
    confidence : float
        Nominal coverage of the conformal interval (e.g. 0.9). Note this is the
        *interval* coverage; the abstention guarantee is handled separately and
        rigorously by SelectiveRiskController.
    """

    def __init__(self, estimator, confidence: float = 0.9):
        self.estimator = estimator
        self.confidence = confidence
        self._api, self._cls = _import_mapie_regressor()
        self._mapie = None

    def fit(self, X_train, y_train, X_calib=None, y_calib=None) -> "ConformalIntervalModel":
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)
        if self._api == "v1":
            # v1 expects an explicit conformalization (calibration) set.
            if X_calib is None:
                # carve one out
                from sklearn.model_selection import train_test_split

                X_train, X_calib, y_train, y_calib = train_test_split(
                    X_train, y_train, test_size=0.3, random_state=0
                )
            self.estimator.fit(X_train, y_train)
            self._mapie = self._cls(
                estimator=self.estimator,
                confidence_level=self.confidence,
                prefit=True,
            )
            self._mapie.conformalize(X_calib, y_calib)
        else:
            # v0: CV+conformal handled internally.
            self._mapie = self._cls(estimator=self.estimator, method="plus", cv=5)
            self._mapie.fit(X_train, y_train)
        return self

    def interval(self, X) -> IntervalResult:
        X = np.asarray(X)
        if self._api == "v1":
            res = self._mapie.predict_interval(X)
            # MAPIE >=1.0 returns (y_pred, intervals) with intervals shape (n,2,1);
            # older 1.x returned just the intervals array.
            if isinstance(res, tuple):
                y_pred, intervals = res
            else:
                y_pred, intervals = self._mapie.predict(X), res
            intervals = np.asarray(intervals)
            lower = intervals[:, 0].ravel()
            upper = intervals[:, 1].ravel()
        else:
            alpha = 1 - self.confidence
            y_pred, y_pis = self._mapie.predict(X, alpha=alpha)
            lower = y_pis[:, 0, 0]
            upper = y_pis[:, 1, 0]
        return IntervalResult(np.asarray(y_pred).ravel(), lower, upper)

    def uncertainty_score(self, X) -> np.ndarray:
        """Per-instance uncertainty = conformal interval width (higher = unsure)."""
        return self.interval(X).width


class CrepesNormalizedModel:
    """
    Difficulty-normalized (and optionally Mondrian) conformal regression via
    ``crepes`` (henrikbostrom/crepes). https://github.com/henrikbostrom/crepes

    Why this and not plain split-conformal? Vanilla split-conformal yields
    *near-constant-width* intervals, so interval width barely discriminates easy
    from hard cases and is a poor abstention signal. A normalized conformal
    predictor scales the interval by a per-instance difficulty estimate
    sigma(x) (here a k-NN estimator over training residuals), producing
    heteroscedastic widths that track local difficulty — exactly what selective
    abstention needs. This is the canonical Boström/Papadopoulos construction,
    reused as-is.

    Parameters
    ----------
    estimator : sklearn regressor
    confidence : float
        Nominal interval coverage.
    k : int
        Neighbourhood size for the k-NN difficulty estimator.
    """

    def __init__(self, estimator, confidence: float = 0.9, k: int = 25):
        try:
            from crepes import WrapRegressor  # type: ignore
            from crepes.extras import DifficultyEstimator  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "crepes is required for normalized conformal. "
                "Install with `pip install crepes`."
            ) from exc
        self._WrapRegressor = WrapRegressor
        self._DifficultyEstimator = DifficultyEstimator
        self.confidence = confidence
        self.k = k
        self._wrap = WrapRegressor(estimator)
        self._de = None

    def fit(self, X_train, y_train, X_calib=None, y_calib=None) -> "CrepesNormalizedModel":
        X_train, y_train = np.asarray(X_train), np.asarray(y_train)
        if X_calib is None:
            from sklearn.model_selection import train_test_split

            X_train, X_calib, y_train, y_calib = train_test_split(
                X_train, y_train, test_size=0.3, random_state=0
            )
        self._wrap.fit(X_train, y_train)
        residuals = np.abs(y_train - self._wrap.learner.predict(X_train))
        self._de = self._DifficultyEstimator().fit(
            X=X_train, residuals=residuals, k=self.k
        )
        self._wrap.calibrate(np.asarray(X_calib), np.asarray(y_calib), de=self._de)
        return self

    def predict(self, X) -> np.ndarray:
        return self._wrap.learner.predict(np.asarray(X))

    def interval(self, X) -> IntervalResult:
        X = np.asarray(X)
        ints = np.asarray(self._wrap.predict_int(X, confidence=self.confidence))
        return IntervalResult(self.predict(X), ints[:, 0], ints[:, 1])

    def uncertainty_score(self, X) -> np.ndarray:
        return self.interval(X).width


class TimeSeriesIntervalModel(ConformalIntervalModel):
    """
    Adaptive Conformal Inference (ACI) / EnbPI variant for sequential data where
    exchangeability fails (financial & commodity series). Falls back to MAPIE's
    time-series regressor when available, otherwise behaves like the split model
    with a rolling re-calibration left to the caller.

    See MAPIE docs: regression with `MapieTimeSeriesRegressor` (EnbPI/ACI).
    """

    def fit(self, X_train, y_train, X_calib=None, y_calib=None):
        try:
            from mapie.regression import MapieTimeSeriesRegressor  # type: ignore

            self._mapie = MapieTimeSeriesRegressor(
                self.estimator, method="enbpi", cv=None
            )
            self.estimator.fit(np.asarray(X_train), np.asarray(y_train))
            self._mapie.fit(np.asarray(X_train), np.asarray(y_train))
            self._api = "ts"
            return self
        except Exception:
            # Library version without the TS regressor: degrade gracefully.
            return super().fit(X_train, y_train, X_calib, y_calib)

    def interval(self, X) -> IntervalResult:
        if getattr(self, "_api", None) == "ts":
            alpha = 1 - self.confidence
            y_pred, y_pis = self._mapie.predict(np.asarray(X), alpha=alpha)
            return IntervalResult(
                np.asarray(y_pred).ravel(), y_pis[:, 0, 0], y_pis[:, 1, 0]
            )
        return super().interval(X)
