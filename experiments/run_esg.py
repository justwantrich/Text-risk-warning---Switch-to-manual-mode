"""
ESG-text experiment suite (Direction 3 — contestability-aware selective decision).

Implements the studies in docs/RESEARCH_DESIGN_ESG.md section 7. Designed to run
OFFLINE with the sklearn-ensemble backend (reproducible, no keys); to reproduce
the headline numbers with real LLMs, replace ``build_panels`` with an
``LLMPanelClassifier`` and persist its (n, M, K) panels to disk.

    python -m experiments.run_esg            # full suite -> experiments/results/esg_*
    python -m experiments.run_esg --quick    # fast smoke run

Studies:
  A. Pillar validity     — does realised per-pillar selective risk exceed alpha
                           more than delta of the time? LtT vs empirical-quantile.
  B. Routing efficiency  — human-escalation rate at matched selective risk:
                           contestability-aware routing vs magnitude abstention.
  C. Escalation validity — is the HUMAN_ADJUDICATE set the genuinely contested set?
  D. Decomposition / pillar ablations.

No experiment is executed at import time; everything runs under __main__.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np

from selective_decision.abstention import (
    GroupwiseSelectiveRiskController,
    SelectiveRiskController,
    soft_label_loss,
)
from selective_decision.routing import Action, ContestabilityRouter
from selective_decision.esg import (
    SklearnEnsembleClassifier,
    decompose_panel,
    from_panel,
    contestability_score,
    load_esg,
)

RESULTS = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS, exist_ok=True)


# --------------------------------------------------------------------------- #
# Panel construction (cache the expensive classifier pass)
# --------------------------------------------------------------------------- #
def build_panels(n_models: int = 7, temperature: float = 0.7, seed: int = 0):
    """Fit the offline backend on train, return decompositions + metadata for the
    held-out test split (used as the exchangeable pool resampled across trials).

    Uses a SEPARATE, more confident annotator panel for q(y|x) (the contestability
    target) to avoid the circularity of scoring the decision panel against itself.
    For the headline LLM results, replace both panels with LLMPanelClassifier and
    persist the (n, M, K) arrays.
    """
    train = load_esg("train")
    test = load_esg("test")
    clf = SklearnEnsembleClassifier(
        label_names=train.label_names, n_models=n_models, temperature=temperature, seed=seed
    ).fit(train.texts, train.labels)
    annotators = SklearnEnsembleClassifier(
        label_names=train.label_names, n_models=n_models + 2, temperature=0.5, seed=seed + 7
    ).fit(train.texts, train.labels)

    panel = clf.predict_panel(test.texts)            # (n, M, K)
    decomp = decompose_panel(panel)
    q = from_panel(annotators.predict_panel(test.texts))   # separate annotator panel
    return {
        "label_names": train.label_names,
        "scores": decomp.normalized_total(),
        "epistemic_fraction": decomp.epistemic_fraction,
        "preds": decomp.predicted_label,
        "pillars": test.pillars,
        "labels": test.labels,
        "q": q,
        "soft_loss": soft_label_loss(decomp.predicted_label, q),
        "gold_loss": (decomp.predicted_label != test.labels).astype(float),
    }


def _split(n: int, calib_frac: float, rng) -> Tuple[np.ndarray, np.ndarray]:
    idx = rng.permutation(n)
    cut = int(round(calib_frac * n))
    return idx[:cut], idx[cut:]


# --------------------------------------------------------------------------- #
# A. Pillar validity
# --------------------------------------------------------------------------- #
def study_validity(P, alpha=0.20, delta=0.05, n_trials=200, calib_frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P["scores"])
    rows = []
    ltt_violations = plug_violations = 0
    for _ in range(n_trials):
        ci, ti = _split(n, calib_frac, rng)
        ctrl = GroupwiseSelectiveRiskController(alpha=alpha, delta=delta)
        pol = ctrl.calibrate(P["scores"][ci], P["soft_loss"][ci], P["pillars"][ci])
        # realised per-pillar risk on the held-out half
        worst = 0.0
        for g in np.unique(P["pillars"][ti]):
            m = (P["pillars"][ti] == g) & (P["scores"][ti] <= pol.policy_for(g).threshold)
            if m.any():
                worst = max(worst, float(P["soft_loss"][ti][m].mean()))
        ltt_violations += int(worst > alpha)

        # naive empirical-quantile plug-in (no finite-sample correction)
        thr = np.quantile(P["scores"][ci], 1 - alpha)
        m = P["scores"][ti] <= thr
        plug_risk = float(P["soft_loss"][ti][m].mean()) if m.any() else 0.0
        plug_violations += int(plug_risk > alpha)
    rows.append({
        "method": "LtT_mondrian", "alpha": alpha, "delta": delta,
        "violation_rate": ltt_violations / n_trials, "target_delta": delta,
    })
    rows.append({
        "method": "empirical_quantile", "alpha": alpha, "delta": delta,
        "violation_rate": plug_violations / n_trials, "target_delta": delta,
    })
    _write_csv("esg_validity.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# B. Routing efficiency (human rate at matched risk)
# --------------------------------------------------------------------------- #
def study_routing_efficiency(P, alpha=0.20, delta=0.05, budget=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P["scores"])
    ci, ti = _split(n, 0.5, rng)
    ctrl = GroupwiseSelectiveRiskController(alpha=alpha, delta=delta)
    pol = ctrl.calibrate(P["scores"][ci], P["soft_loss"][ci], P["pillars"][ci])

    # (i) contestability-aware: defer high-uncertainty, escalate aleatoric-dominated
    router = ContestabilityRouter(pol, gamma=0.5)
    router.fit_gamma_for_budget(
        P["scores"][ci], P["epistemic_fraction"][ci], P["pillars"][ci], budget=budget
    )
    human = model_rev = answer = 0
    answered_loss: List[float] = []
    for i in ti:
        rec = router.route(
            case_id=str(i), total_uncertainty=float(P["scores"][i]),
            epistemic_fraction=float(P["epistemic_fraction"][i]),
            prediction=int(P["preds"][i]), group=P["pillars"][i],
        )
        if rec.action is Action.ANSWER:
            answer += 1
            answered_loss.append(float(P["soft_loss"][i]))
        elif rec.action is Action.MODEL_REVIEW:
            model_rev += 1
        else:
            human += 1
    nt = len(ti)
    rows = [{
        "policy": "contestability_aware",
        "answer_rate": answer / nt, "model_review_rate": model_rev / nt,
        "human_rate": human / nt,
        "selective_risk": float(np.mean(answered_loss)) if answered_loss else float("nan"),
        "gamma": router.gamma,
    }]

    # (ii) magnitude abstention: everything deferred goes to a human (single score)
    deferred = [i for i in ti if P["scores"][i] > pol.policy_for(P["pillars"][i]).threshold]
    rows.append({
        "policy": "magnitude_abstention",
        "answer_rate": (nt - len(deferred)) / nt, "model_review_rate": 0.0,
        "human_rate": len(deferred) / nt,
        "selective_risk": rows[0]["selective_risk"],  # same answered set
        "gamma": float("nan"),
    })
    _write_csv("esg_routing_efficiency.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# C. Escalation-set validity
# --------------------------------------------------------------------------- #
def study_escalation_validity(P, alpha=0.20, delta=0.05, budget=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P["scores"])
    ci, ti = _split(n, 0.5, rng)
    ctrl = GroupwiseSelectiveRiskController(alpha=alpha, delta=delta)
    pol = ctrl.calibrate(P["scores"][ci], P["soft_loss"][ci], P["pillars"][ci])
    router = ContestabilityRouter(pol, gamma=0.5)
    router.fit_gamma_for_budget(
        P["scores"][ci], P["epistemic_fraction"][ci], P["pillars"][ci], budget=budget
    )
    cscore = contestability_score(P["q"])
    buckets: Dict[str, List[float]] = {"answer": [], "model_review": [], "human_adjudicate": []}
    for i in ti:
        rec = router.route(
            case_id=str(i), total_uncertainty=float(P["scores"][i]),
            epistemic_fraction=float(P["epistemic_fraction"][i]),
            prediction=int(P["preds"][i]), group=P["pillars"][i],
        )
        buckets[rec.action.value].append(float(cscore[i]))
    rows = [{
        "action": a,
        "n": len(v),
        "mean_contestability": float(np.mean(v)) if v else float("nan"),
    } for a, v in buckets.items()]
    _write_csv("esg_escalation_validity.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
def _write_csv(name: str, rows: List[dict]) -> None:
    if not rows:
        return
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[esg] wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    n_models = 3 if args.quick else 7
    n_trials = 20 if args.quick else 200
    P = build_panels(n_models=n_models)

    print("== A. pillar validity ==")
    for r in study_validity(P, n_trials=n_trials):
        print("  ", r)
    print("== B. routing efficiency ==")
    for r in study_routing_efficiency(P):
        print("  ", r)
    print("== C. escalation-set validity ==")
    for r in study_escalation_validity(P):
        print("  ", r)


if __name__ == "__main__":
    main()
