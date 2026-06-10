"""
Tests for the risk-control core. These assert the *statistical contract*:
the certified policy must control selective risk on held-out data, and the
HB p-value / threshold logic must behave monotonically.

Run:  pytest -q
"""

import numpy as np

from selective_decision.abstention import (
    SelectiveRiskController,
    hoeffding_bentkus_pvalue,
    absolute_error_loss,
)
from selective_decision.evaluation.risk_coverage import risk_coverage_curve


def test_hb_pvalue_monotonic_in_empirical_risk():
    # lower empirical risk => stronger evidence (smaller p-value)
    p_low = hoeffding_bentkus_pvalue(0.02, n=500, alpha=0.1)
    p_high = hoeffding_bentkus_pvalue(0.09, n=500, alpha=0.1)
    assert p_low < p_high
    # empirical risk above alpha cannot be certified
    assert hoeffding_bentkus_pvalue(0.2, n=500, alpha=0.1) == 1.0


def test_more_data_tightens_certification():
    p_small = hoeffding_bentkus_pvalue(0.05, n=50, alpha=0.1)
    p_large = hoeffding_bentkus_pvalue(0.05, n=5000, alpha=0.1)
    assert p_large < p_small


def test_selective_risk_controlled_out_of_sample():
    rng = np.random.default_rng(0)
    n = 8000
    # score correlates with error probability: high score -> likely wrong
    score = rng.uniform(0, 1, n)
    p_err = np.clip(score, 0, 1)  # P(bad) grows with uncertainty
    loss = (rng.uniform(0, 1, n) < p_err).astype(float)

    cal, te = slice(0, n // 2), slice(n // 2, n)
    ctrl = SelectiveRiskController(alpha=0.10, delta=0.05)
    policy = ctrl.calibrate(score[cal], loss[cal])

    assert policy.certified
    accept = policy.accept_mask(score[te])
    realized = loss[te][accept].mean()
    # out-of-sample selective risk should respect alpha up to finite-sample slack
    assert realized <= 0.10 + 0.03


def test_abstain_all_when_uncontrollable():
    # every case is wrong -> nothing can be certified at alpha=0.1
    score = np.linspace(0, 1, 200)
    loss = np.ones_like(score)
    policy = SelectiveRiskController(alpha=0.10, delta=0.05).calibrate(score, loss)
    assert not policy.certified
    assert policy.accept_mask(score).sum() == 0


def test_risk_coverage_curve_shapes():
    rng = np.random.default_rng(1)
    score = rng.uniform(0, 1, 300)
    loss = (rng.uniform(0, 1, 300) < score).astype(float)
    rc = risk_coverage_curve(score, loss, n_points=50)
    assert len(rc.coverages) == len(rc.risks) == 50
    assert 0.0 <= rc.aurc <= 1.0
    # coverage should be increasing
    assert np.all(np.diff(rc.coverages) >= -1e-9)


def test_absolute_error_loss():
    y = np.array([10.0, 20.0, 30.0])
    pred = np.array([10.5, 23.0, 30.0])
    loss = absolute_error_loss(y, pred, tol=1.0)
    assert list(loss) == [0.0, 1.0, 0.0]
