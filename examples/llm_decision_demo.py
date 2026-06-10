"""
Demo: selective abstention for an LLM numeric-judgement task, using
cross-model disagreement as the uncertainty signal.

To keep this runnable offline, we use *mock* generators (deterministic toy
"models" with controllable disagreement). In production you replace the mock
callables with real ones — e.g. an Anthropic client, a local vLLM/Ollama
endpoint, or LM-Polygraph's SemanticEntropy estimator — without changing any of
the calibration / routing / evaluation code.

Run:
    python examples/llm_decision_demo.py
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from selective_decision import SelectiveDecisionPipeline, absolute_error_loss  # noqa: E402
from selective_decision.uncertainty.llm import CrossModelDisagreement  # noqa: E402


# --------------------------------------------------------------------------- #
# Toy task: "estimate the fair value (numeric) for case k". Ground truth known
# only at calibration time. Some cases are intrinsically ambiguous -> the mock
# models disagree more, which should drive abstention.
# --------------------------------------------------------------------------- #
def make_cases(n=600, seed=1):
    rng = np.random.default_rng(seed)
    truth = rng.uniform(50, 150, n)
    difficulty = rng.uniform(0, 1, n)  # higher -> models disagree & err more
    return truth, difficulty


def build_mock_generators(truth, difficulty, seed=2):
    """3 'models' whose answers scatter around truth with difficulty-scaled noise."""
    rng = np.random.default_rng(seed)
    biases = [0.0, 2.0, -3.0]

    def make_gen(bias):
        def gen(prompt: str) -> str:
            k = int(re.search(r"case=(\d+)", prompt).group(1))
            noise = rng.normal(0, 1 + 18 * difficulty[k])
            val = truth[k] + bias + noise
            return f"My estimate is {val:.2f}."
        return gen

    return [make_gen(b) for b in biases]


def parse_number(text):
    m = re.search(r"[-+]?\d+\.?\d*", text)
    return float(m.group()) if m else None


def consensus_prediction(generators, parser, prompt):
    vals = [parser(g(prompt)) for g in generators]
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else np.nan


def main():
    truth, difficulty = make_cases()
    gens = build_mock_generators(truth, difficulty)
    prompts = [f"Estimate fair value for case={k}." for k in range(len(truth))]

    uq = CrossModelDisagreement(gens, parser=parse_number, n_samples_per_model=1)

    # split into calibration / test
    n = len(truth)
    idx_cal, idx_te = np.arange(0, n // 2), np.arange(n // 2, n)

    def block(idx):
        scores = uq.uncertainty_score([prompts[i] for i in idx])
        preds = np.array([consensus_prediction(gens, parse_number, prompts[i]) for i in idx])
        return scores, preds

    cal_scores, cal_pred = block(idx_cal)
    te_scores, te_pred = block(idx_te)

    TOL = 8.0  # a judgement is 'bad' if off by more than 8 units
    cal_losses = absolute_error_loss(truth[idx_cal], cal_pred, tol=TOL)

    pipe = SelectiveDecisionPipeline(
        uncertainty_model=uq,
        loss_fn=absolute_error_loss,
        alpha=0.15,
        delta=0.05,
        review_margin=0.2,
    )
    report = pipe.run(
        calib_scores=cal_scores,
        calib_losses=cal_losses,
        test_scores=te_scores,
        test_predictions=list(te_pred),
    )
    print(report, "\n")

    accept = report.policy.accept_mask(te_scores)
    if accept.any():
        realized = absolute_error_loss(truth[idx_te][accept], te_pred[accept], tol=TOL).mean()
        print(
            f"TEST: answered {accept.mean():.1%}, realized selective risk="
            f"{realized:.3f} (target {report.policy.alpha})"
        )


if __name__ == "__main__":
    main()
