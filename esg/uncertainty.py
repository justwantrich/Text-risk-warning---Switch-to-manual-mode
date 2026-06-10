"""
Epistemic / aleatoric uncertainty decomposition for LLM *classification* decisions.

This is the methodological core of the ESG-text path. Given a **panel** of
predictive distributions for one input -- one distribution per model / prompt /
temperature, each estimated by self-consistency sampling -- we split the
predictive uncertainty into:

    total      H_tot = H( mean_m p_m )            (predictive entropy)
    aleatoric  H_alea = mean_m H( p_m )           (expected entropy)
    epistemic  I      = H_tot - H_alea            (mutual information, BALD)

This is the standard information-theoretic decomposition (Houlsby et al. 2011,
*BALD*; Depeweg et al. 2018; Kendall & Gal 2017). The reading that drives routing:

  * **aleatoric-dominated** (the panel *consistently* spreads across labels) =
    genuine contestability -> a human must adjudicate.
  * **epistemic-dominated** (the panel *confidently disagrees*) = a knowledge gap
    a better model / retrieved precedent might close -> model review.

For free-text answers this generalises to **semantic entropy** (Farquhar et al.,
*Nature* 2024): cluster sampled answers by meaning with an NLI model and take the
entropy over meaning-clusters. For discrete ESG labels the meaning-clusters are
the classes themselves, so semantic entropy reduces to the label-distribution
entropy computed here; ``semantic_entropy_from_rationales`` is the documented hook
for the NLI generalisation.

Everything here is pure-numpy and dependency-free so it runs anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


def _entropy(p: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Shannon entropy in nats along ``axis`` for a (normalised) distribution."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0)
    p = p / p.sum(axis=axis, keepdims=True)
    return -np.sum(p * np.log(p), axis=axis)


@dataclass
class UncertaintyDecomposition:
    """Per-instance decomposition. All entropies are in nats.

    ``epistemic_fraction`` = epistemic / total, clipped to [0, 1]; it is the
    routing signal consumed by :class:`ContestabilityRouter` (how much of the
    deferral reason is "the model doesn't know" vs "the case is contestable").
    """

    total: np.ndarray            # (n,) predictive entropy
    aleatoric: np.ndarray        # (n,) expected entropy
    epistemic: np.ndarray        # (n,) mutual information
    mean_distribution: np.ndarray  # (n, K) panel-averaged class distribution

    @property
    def epistemic_fraction(self) -> np.ndarray:
        denom = np.where(self.total > 1e-12, self.total, 1e-12)
        return np.clip(self.epistemic / denom, 0.0, 1.0)

    @property
    def predicted_label(self) -> np.ndarray:
        """Plurality label under the panel-averaged distribution."""
        return np.argmax(self.mean_distribution, axis=1)

    def normalized_total(self, n_classes: Optional[int] = None) -> np.ndarray:
        """Total entropy rescaled to [0, 1] by log(K) — convenient as the
        abstention score fed to the (Groupwise)SelectiveRiskController."""
        k = n_classes or self.mean_distribution.shape[1]
        return self.total / np.log(max(k, 2))


def decompose_panel(panel_distributions: np.ndarray) -> UncertaintyDecomposition:
    """Decompose a panel of predictive distributions.

    Parameters
    ----------
    panel_distributions : array (n, M, K)
        For each of ``n`` instances, ``M`` predictive distributions over ``K``
        classes (one per model / prompt / temperature). Rows over the K axis
        should be (approximately) normalised; we renormalise defensively.

    Returns
    -------
    UncertaintyDecomposition
    """
    p = np.asarray(panel_distributions, dtype=float)
    if p.ndim != 3:
        raise ValueError("panel_distributions must be (n, M, K)")
    p = np.clip(p, 1e-12, None)
    p = p / p.sum(axis=2, keepdims=True)

    mean_dist = p.mean(axis=1)                     # (n, K)
    total = _entropy(mean_dist, axis=1)            # (n,)
    per_model_entropy = _entropy(p, axis=2)        # (n, M)
    aleatoric = per_model_entropy.mean(axis=1)     # (n,)
    epistemic = np.clip(total - aleatoric, 0.0, None)
    return UncertaintyDecomposition(
        total=total,
        aleatoric=aleatoric,
        epistemic=epistemic,
        mean_distribution=mean_dist,
    )


def panel_from_label_samples(
    samples: Sequence[Sequence[Sequence[int]]], n_classes: int
) -> np.ndarray:
    """Build a (n, M, K) panel from raw sampled *labels*.

    Parameters
    ----------
    samples : nested list  samples[i][m] = list of sampled int labels for
        instance ``i`` from model ``m`` (self-consistency draws).
    n_classes : K.

    Each model's distribution is the empirical histogram of its label draws
    (additively smoothed), so a model that always returns the same label has ~0
    entropy (aleatoric) while models returning different labels create epistemic
    disagreement.
    """
    n = len(samples)
    M = max(len(s) for s in samples) if n else 0
    panel = np.full((n, M, n_classes), 1.0 / n_classes, dtype=float)
    for i, per_model in enumerate(samples):
        for m, labels in enumerate(per_model):
            hist = np.ones(n_classes, dtype=float) * 0.5  # Laplace-ish smoothing
            for lab in labels:
                if 0 <= lab < n_classes:
                    hist[lab] += 1.0
            panel[i, m] = hist / hist.sum()
    return panel


def semantic_entropy_from_rationales(*args, **kwargs):  # pragma: no cover
    """Hook for the free-text generalisation (NLI meaning-clustering).

    For discrete ESG labels the meaning clusters ARE the classes, so semantic
    entropy equals the label-distribution entropy already returned by
    ``decompose_panel``. If you later let the LLM emit free-text rationales,
    cluster them with an NLI model (e.g. via LM-Polygraph's SemanticEntropy) and
    feed the cluster distribution in here. Intentionally not implemented to avoid a
    heavy NLI dependency on the default path.
    """
    raise NotImplementedError(
        "Free-text semantic entropy is a documented extension hook. For discrete "
        "labels use decompose_panel (semantic entropy == label-distribution "
        "entropy). See docs/RESEARCH_DESIGN_ESG.md section 4."
    )
