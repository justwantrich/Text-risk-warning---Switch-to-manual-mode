"""
Contestability: the human label distribution q(y|x) and the diagnostics that make
the escalation claim falsifiable.

The conceptual core of the ESG reframing (contribution C1): an ESG label is often
not a single gold value but a *distribution* over what qualified annotators would
say. We represent that as ``q(y|x)`` (rows of a (n, K) simplex) and score a
prediction with the contestability-aware ``soft_label_loss`` (see
``selective_decision.abstention``):  L = 1 - q(y_hat | x).

Three ways to obtain q, in increasing order of evidential strength:
  1. ``from_panel``      — proxy from a model/LLM annotator panel (released data).
  2. ``from_annotations``— from real multi-annotator labels (a human-labelled
                            subset; the paper MUST validate the proxy against this).
  3. one-hot              — degenerate single-gold case (recovers 0/1 loss).

The headline *escalation-set validity* check (contribution C3) lives here:
``contestability_report`` confirms the HUMAN_ADJUDICATE set really is the
contested set (high q-entropy), not merely the low-confidence set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .uncertainty import _entropy


def from_panel(panel_distributions: np.ndarray) -> np.ndarray:
    """q(y|x) as the panel-averaged distribution (proxy from a model panel).

    panel_distributions : (n, M, K). Returns (n, K).
    """
    p = np.asarray(panel_distributions, dtype=float)
    if p.ndim != 3:
        raise ValueError("expected (n, M, K)")
    q = p.mean(axis=1)
    return q / q.sum(axis=1, keepdims=True)


def from_annotations(annotations: Sequence[Sequence[int]], n_classes: int) -> np.ndarray:
    """q(y|x) as the empirical label histogram from real multiple annotators.

    annotations[i] = list of integer labels assigned to item i by the panel.
    Items with no annotations get a uniform distribution.
    """
    n = len(annotations)
    q = np.full((n, n_classes), 1.0 / n_classes, dtype=float)
    for i, labs in enumerate(annotations):
        if not len(labs):
            continue
        h = np.zeros(n_classes, dtype=float)
        for lab in labs:
            if 0 <= lab < n_classes:
                h[lab] += 1.0
        if h.sum() > 0:
            q[i] = h / h.sum()
    return q


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Degenerate q for the single-gold-label case (recovers 0/1 loss)."""
    labels = np.asarray(labels, dtype=int)
    q = np.zeros((labels.shape[0], n_classes), dtype=float)
    q[np.arange(labels.shape[0]), labels] = 1.0
    return q


def contestability_score(q: np.ndarray) -> np.ndarray:
    """Normalised entropy of q(y|x) in [0, 1] — 0 = consensus, 1 = maximally
    contested. This is the ground-truth-ish *contestability* signal the router's
    HUMAN_ADJUDICATE set is supposed to capture."""
    q = np.asarray(q, dtype=float)
    K = q.shape[1]
    return _entropy(q, axis=1) / np.log(max(K, 2))


@dataclass
class ContestabilityReport:
    """The escalation-set validity result (contribution C3)."""

    mean_contestability: Dict[str, float]   # action -> mean contestability score
    n_by_action: Dict[str, int]
    separation: float                       # human-adjudicate minus answer means

    def __str__(self) -> str:
        rows = " | ".join(
            f"{a}: {self.mean_contestability.get(a, float('nan')):.3f} "
            f"(n={self.n_by_action.get(a, 0)})"
            for a in ("answer", "model_review", "human_adjudicate")
        )
        return (
            f"contestability by action -> {rows}\n"
            f"escalation-set validity (human_adjudicate - answer) = {self.separation:+.3f}  "
            f"(positive & large = the escalated set is genuinely the contested set)"
        )


def contestability_report(records, q: np.ndarray) -> ContestabilityReport:
    """Aggregate the per-case contestability of q by routed action.

    Parameters
    ----------
    records : sequence of DecisionRecord (must align positionally with ``q``); we
        read ``record.action.value``.
    q : (n, K) human/panel label distribution for the SAME cases.
    """
    cscore = contestability_score(q)
    by_action: Dict[str, List[float]] = {}
    for rec, c in zip(records, cscore):
        by_action.setdefault(rec.action.value, []).append(float(c))
    mean_c = {a: float(np.mean(v)) for a, v in by_action.items()}
    n_by = {a: len(v) for a, v in by_action.items()}
    sep = mean_c.get("human_adjudicate", float("nan")) - mean_c.get("answer", float("nan"))
    return ContestabilityReport(mean_contestability=mean_c, n_by_action=n_by, separation=sep)
