"""
Contestability-aware selective ESG classification — end-to-end, OFFLINE.

Runs the whole Direction-3 (ESG-text) pipeline on the real FinanceMTEB/ESG data
using the offline sklearn-ensemble backend (no network, no LLM keys), so the
mechanics are reproducible anywhere. Swap ``SklearnEnsembleClassifier`` for
``LLMPanelClassifier`` to run the headline experiment with real LLMs — nothing
else changes.

What it demonstrates:
  * panel -> epistemic/aleatoric decomposition
  * per-pillar (Mondrian) certified abstention thresholds
  * budget-constrained 3-way routing (answer / model-review / human-adjudicate)
  * retrieval of adjudicated precedents for deferred cases
  * the escalation-set validity check (is the human pile the *contested* pile?)

Run:  python examples/esg_selective_decision_demo.py
"""

from __future__ import annotations

import os
import sys

# Support the documented direct invocation from a source checkout.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from selective_decision.esg import (
    SklearnEnsembleClassifier,
    ESGSelectiveDecisionPipeline,
    CaseMemory,
    from_panel,
    load_esg,
    calib_test_split,
)


def main() -> None:
    # 1) Data: fit the classifier + case memory on train; calibrate & route on test.
    train = load_esg("train")
    test = load_esg("test")
    calib, evalset = calib_test_split(test, calib_frac=0.5, seed=0)
    print(f"train={len(train)}  calib={len(calib)}  eval={len(evalset)}  "
          f"pillars={train.label_names}")

    # 2) DECISION model: offline TF-IDF + bagged-logistic panel
    #    (M members = epistemic axis; per-member proba = aleatoric axis).
    clf = SklearnEnsembleClassifier(
        label_names=train.label_names, n_models=7, temperature=0.7, seed=0
    ).fit(train.texts, train.labels)

    # 2b) ANNOTATOR PANEL (proxy for human disagreement): a SEPARATE, more diverse
    #     model -> its panel-averaged distribution q(y|x) is the contestability
    #     target. Distinct from the decision model to avoid circularity. For the
    #     paper, replace this with a real human multi-annotated subset (docs §8).
    annotators = SklearnEnsembleClassifier(
        label_names=train.label_names, n_models=9, temperature=0.5, seed=7
    ).fit(train.texts, train.labels)
    q_calib = from_panel(annotators.predict_panel(calib.texts))
    q_eval = from_panel(annotators.predict_panel(evalset.texts))

    # 3) Historical case memory for precedent retrieval (adjudication support).
    memory = CaseMemory().fit(train.texts, train.labels)

    # 4) Pipeline: per-pillar risk control, escalate <= 15% of cases to humans.
    # NB: per-pillar (Mondrian) control is honest about data it cannot certify.
    # 'governance' has too few calibration samples (< min_group_size) to earn a
    # finite-sample guarantee, so it is fail-safe fully escalated until more
    # labelled data accrues — exactly the behaviour a regulator should want.
    pipe = ESGSelectiveDecisionPipeline(
        classifier=clf,
        alpha=0.20,            # <= 20% contestability-weighted error among answered
        delta=0.05,            # at 95% confidence, per pillar
        group_by="pillar",
        escalation_budget=0.15,
        case_memory=memory,
        retrieval_k=5,
    )

    # Calibrate against the soft contestability loss L = 1 - q(y_hat|x).
    pipe.calibrate(calib.texts, pillars=calib.pillars, q=q_calib)

    report = pipe.route(
        evalset.texts, pillars=evalset.pillars, q=q_eval
    )
    print("\n" + str(report))

    report.save_audit_log("examples/esg_audit_log.jsonl")
    print("\naudit log -> examples/esg_audit_log.jsonl")

    # show one escalated case with its retrieved precedent
    for rec in report.records:
        if rec.action.value == "human_adjudicate" and "retrieved_precedents" in rec.extra:
            print("\nexample HUMAN_ADJUDICATE case:")
            print("  text:", rec.extra["text"][:160])
            print("  epistemic_fraction:", round(rec.epistemic_fraction, 3))
            print("  precedents:", rec.extra["retrieved_precedents"][:240])
            break


if __name__ == "__main__":
    main()
