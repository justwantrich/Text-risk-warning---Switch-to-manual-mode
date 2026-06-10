"""
Statistical-contract tests for the ESG-text (contestability-aware) path.

All offline and dependency-light: a tiny in-memory classifier stands in for the
sklearn / LLM backends so the suite needs neither the CSV nor heavy deps.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_decision.abstention import (
    GroupwiseSelectiveRiskController,
    soft_label_loss,
)
from selective_decision.routing import Action, ContestabilityRouter
from selective_decision.esg import (
    BaseTextClassifier,
    decompose_panel,
    panel_from_label_samples,
    contestability_report,
    contestability_score,
    from_panel,
    one_hot,
    ESGSelectiveDecisionPipeline,
)


# --------------------------------------------------------------------------- #
# Decomposition
# --------------------------------------------------------------------------- #
def test_decomposition_identities():
    rng = np.random.default_rng(0)
    panel = rng.dirichlet(np.ones(4), size=(50, 6))  # (n, M, K)
    d = decompose_panel(panel)
    # total = aleatoric + epistemic (up to clipping), all non-negative
    assert np.all(d.epistemic >= -1e-9)
    assert np.all(d.aleatoric >= -1e-9)
    np.testing.assert_allclose(d.total, d.aleatoric + d.epistemic, atol=1e-6)
    assert np.all(d.epistemic_fraction >= 0) and np.all(d.epistemic_fraction <= 1)


def test_aleatoric_vs_epistemic_regimes():
    K = 3
    # all members agree & confident -> ~0 total, ~0 epistemic
    confident = np.tile(np.eye(K)[0], (1, 4, 1)).reshape(1, 4, K)
    dc = decompose_panel(confident)
    assert dc.total[0] < 0.05 and dc.epistemic[0] < 0.05

    # members confidently DISAGREE -> high epistemic (knowledge gap)
    disagree = np.stack([np.eye(K)[m % K] for m in range(3)])[None]  # (1,3,K)
    dd = decompose_panel(disagree)
    assert dd.epistemic[0] > dd.aleatoric[0]

    # every member is internally uniform -> high aleatoric, ~0 epistemic (contested)
    uniform = np.full((1, 4, K), 1.0 / K)
    du = decompose_panel(uniform)
    assert du.aleatoric[0] > du.epistemic[0]
    assert du.epistemic[0] < 1e-6


def test_panel_from_label_samples_shapes():
    samples = [[[0, 0, 1], [2]], [[1], [1, 1]]]
    panel = panel_from_label_samples(samples, n_classes=3)
    assert panel.shape == (2, 2, 3)
    np.testing.assert_allclose(panel.sum(axis=2), 1.0, atol=1e-6)


# --------------------------------------------------------------------------- #
# Contestability loss
# --------------------------------------------------------------------------- #
def test_soft_label_loss_bounds_and_values():
    q = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    # predict the consensus label -> 0 loss; predict in contested case -> 0.5
    loss = soft_label_loss(np.array([0, 0]), q)
    np.testing.assert_allclose(loss, [0.0, 0.5])
    assert np.all((loss >= 0) & (loss <= 1))


def test_one_hot_recovers_zero_one_loss():
    labels = np.array([0, 1, 2])
    q = one_hot(labels, 3)
    assert np.allclose(soft_label_loss(np.array([0, 0, 2]), q), [0.0, 1.0, 0.0])


# --------------------------------------------------------------------------- #
# Groupwise (Mondrian) controller
# --------------------------------------------------------------------------- #
def test_groupwise_controller_per_group_validity():
    rng = np.random.default_rng(1)
    n = 1200
    groups = rng.choice(["E", "S", "G"], size=n)
    scores = rng.uniform(0, 1, n)
    # loss correlated with score so a low threshold controls risk
    losses = (rng.uniform(0, 1, n) < scores * 0.6).astype(float)
    ctrl = GroupwiseSelectiveRiskController(alpha=0.10, delta=0.05)
    pol = ctrl.calibrate(scores, losses, groups)
    assert set(pol.policies.keys()) == {"E", "S", "G"}
    # certified groups must have empirical accepted-risk <= alpha on calib
    for g, p in pol.policies.items():
        if p.certified and p.n_accepted > 0:
            assert p.calib_selective_risk <= p.alpha + 1e-9


# --------------------------------------------------------------------------- #
# Contestability router
# --------------------------------------------------------------------------- #
def _toy_policy():
    rng = np.random.default_rng(2)
    n = 800
    scores = rng.uniform(0, 1, n)
    losses = (rng.uniform(0, 1, n) < scores * 0.5).astype(float)
    groups = np.zeros(n, dtype=int)
    return GroupwiseSelectiveRiskController(alpha=0.15, delta=0.1).calibrate(
        scores, losses, groups
    )


def test_router_three_actions():
    pol = _toy_policy()
    r = ContestabilityRouter(pol, gamma=0.5)
    lam = pol.policy_for(0).threshold
    # below threshold -> ANSWER regardless of fraction
    assert r.route("a", total_uncertainty=lam - 0.01, epistemic_fraction=0.9, group=0).action is Action.ANSWER
    # above threshold, epistemic-dominated -> MODEL_REVIEW
    assert r.route("b", total_uncertainty=lam + 0.5, epistemic_fraction=0.9, group=0).action is Action.MODEL_REVIEW
    # above threshold, aleatoric-dominated -> HUMAN_ADJUDICATE
    assert r.route("c", total_uncertainty=lam + 0.5, epistemic_fraction=0.1, group=0).action is Action.HUMAN_ADJUDICATE


def test_budget_constraint_respected():
    pol = _toy_policy()
    rng = np.random.default_rng(3)
    n = 800
    tot = rng.uniform(0, 1, n)
    frac = rng.uniform(0, 1, n)
    groups = np.zeros(n, dtype=int)
    r = ContestabilityRouter(pol)
    r.fit_gamma_for_budget(tot, frac, groups, budget=0.10)
    lam = pol.policy_for(0).threshold
    human = np.mean([(tot[i] > lam) and (frac[i] < r.gamma) for i in range(n)])
    assert human <= 0.10 + 1e-9


# --------------------------------------------------------------------------- #
# End-to-end pipeline with a tiny in-memory classifier
# --------------------------------------------------------------------------- #
class _ToyClassifier(BaseTextClassifier):
    """Deterministic panel from text length parity — enough to exercise wiring."""

    label_names = ["environmental", "governance", "non-esg", "social"]

    def predict_panel(self, texts):
        rng = np.random.default_rng(123)
        out = []
        for t in texts:
            base = np.ones(4) * 0.05
            base[len(t) % 4] += 1.0
            base = base / base.sum()
            members = rng.dirichlet(base * 20, size=5)  # 5 members
            out.append(members)
        return np.stack(out)


def test_pipeline_end_to_end():
    texts = [f"disclosure text number {i} about climate and audit" * (1 + i % 3)
             for i in range(200)]
    pillars = np.array(["environmental", "social", "governance", "non-esg"] * 50, dtype=object)
    labels = np.array([i % 4 for i in range(200)])
    clf = _ToyClassifier()
    pipe = ESGSelectiveDecisionPipeline(
        classifier=clf, alpha=0.2, delta=0.1, group_by="pillar",
        escalation_budget=0.2, min_group_size=10,
    )
    pipe.calibrate(texts[:120], pillars=pillars[:120], labels=labels[:120])
    report = pipe.route(texts[120:], pillars=pillars[120:], labels=labels[120:])
    counts = report.action_counts()
    assert sum(counts.values()) == 80
    assert set(counts) >= {"answer", "model_review", "human_adjudicate"}
    assert report.contestability is not None


def test_contestability_report_separation_sign():
    # construct records where human-adjudicate cases are the high-entropy ones
    from selective_decision.routing import DecisionRecord
    q = np.array([[1.0, 0, 0, 0]] * 3 + [[0.25, 0.25, 0.25, 0.25]] * 3)
    recs = [DecisionRecord(case_id=str(i), action=Action.ANSWER, uncertainty_score=0,
                           threshold=0) for i in range(3)]
    recs += [DecisionRecord(case_id=str(i), action=Action.HUMAN_ADJUDICATE,
                            uncertainty_score=0, threshold=0) for i in range(3)]
    rep = contestability_report(recs, q)
    assert rep.separation > 0.5  # contested pile is far more contested than answered
