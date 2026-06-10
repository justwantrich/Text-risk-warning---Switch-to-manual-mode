"""
Similar-case retrieval / historical case memory.

Scoped to two jobs that each map to a contribution (it is NOT a free-standing RAG
system):

  1. **Adjudication support (C3 deployment).** For a MODEL_REVIEW or
     HUMAN_ADJUDICATE case, retrieve the most similar *previously adjudicated*
     disclosures and surface them (text + label) so a model retry or a human
     reviewer sees precedent instead of a cold case.

  2. **Conditional calibration variable (C2).** The agreement among a case's
     retrieved neighbours' labels is a cheap difficulty signal. Bucketing it
     yields groups for Mondrian risk control (``GroupwiseSelectiveRiskController``)
     orthogonal to the ESG pillar — "is this case in a clean or a contested
     neighbourhood of the label space?".

Default backend is offline TF-IDF + cosine (no embedding service needed). Pass any
``embedder(texts) -> (n, d) array`` to swap in sentence-transformers / an API
embedder without touching callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np


@dataclass
class RetrievedCase:
    index: int
    text: str
    label: int
    similarity: float


@dataclass
class RetrievalResult:
    neighbors: List[RetrievedCase]
    neighbor_agreement: float   # fraction of neighbours sharing their plurality label
    majority_label: int

    def precedent_text(self, max_chars: int = 200) -> str:
        return " || ".join(
            f"[{c.label}] {c.text[:max_chars]}" for c in self.neighbors
        )


class CaseMemory:
    """A searchable store of adjudicated disclosures.

    Parameters
    ----------
    embedder : optional ``texts -> (n, d) ndarray``. Default: TF-IDF vectors.
    """

    def __init__(self, embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None):
        self._embedder = embedder
        self._vectorizer = None
        self._matrix = None       # (N, d) row-normalised
        self._texts: List[str] = []
        self._labels: np.ndarray = np.empty(0, dtype=int)

    # --- build -------------------------------------------------------------- #
    def fit(self, texts: Sequence[str], labels: np.ndarray) -> "CaseMemory":
        self._texts = list(texts)
        self._labels = np.asarray(labels, dtype=int)
        self._matrix = self._normalize(self._embed(texts, fit=True))
        return self

    def _embed(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        if self._embedder is not None:
            return np.asarray(self._embedder(texts), dtype=float)
        from sklearn.feature_extraction.text import TfidfVectorizer

        if fit or self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(
                max_features=20000, ngram_range=(1, 2), sublinear_tf=True
            )
            return self._vectorizer.fit_transform(texts).toarray()
        return self._vectorizer.transform(texts).toarray()

    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-12, None)

    # --- query -------------------------------------------------------------- #
    def query(self, texts: Sequence[str], k: int = 5) -> List[RetrievalResult]:
        if self._matrix is None:
            raise RuntimeError("Call fit(...) before query(...).")
        q = self._normalize(self._embed(texts, fit=False))
        sims = q @ self._matrix.T                      # (n_query, N) cosine
        results: List[RetrievalResult] = []
        for row in sims:
            top = np.argsort(-row)[:k]
            neigh = [
                RetrievedCase(
                    index=int(j),
                    text=self._texts[int(j)],
                    label=int(self._labels[int(j)]),
                    similarity=float(row[int(j)]),
                )
                for j in top
            ]
            labs = np.array([c.label for c in neigh])
            if len(labs):
                vals, counts = np.unique(labs, return_counts=True)
                maj = int(vals[np.argmax(counts)])
                agree = float(counts.max() / counts.sum())
            else:
                maj, agree = -1, 0.0
            results.append(
                RetrievalResult(neighbors=neigh, neighbor_agreement=agree, majority_label=maj)
            )
        return results

    def neighbor_agreement(self, texts: Sequence[str], k: int = 5) -> np.ndarray:
        """Just the (n,) agreement signal — a conditioning variable for calibration."""
        return np.array([r.neighbor_agreement for r in self.query(texts, k=k)])


def agreement_buckets(agreement: np.ndarray, n_buckets: int = 3) -> np.ndarray:
    """Bucket neighbour-agreement into ordinal groups for Mondrian risk control.

    Returns string labels like 'agree_lo' / 'agree_mid' / 'agree_hi' so they read
    cleanly in audit logs and can be combined with the ESG pillar if desired.
    """
    agreement = np.asarray(agreement, dtype=float)
    edges = np.quantile(agreement, np.linspace(0, 1, n_buckets + 1)[1:-1])
    idx = np.digitize(agreement, edges)
    names = (
        ["agree_lo", "agree_hi"]
        if n_buckets == 2
        else ["agree_lo", "agree_mid", "agree_hi"][:n_buckets]
        + [f"agree_{i}" for i in range(3, n_buckets)]
    )
    return np.array([names[min(i, len(names) - 1)] for i in idx], dtype=object)
