"""
ESG text classifier backends, all exposing one contract:

    predict_panel(texts) -> array (n, M, K)

i.e. for each input, a **panel** of M predictive distributions over K classes —
exactly what the epistemic/aleatoric decomposition consumes. Swapping the
backend (offline sklearn ensemble  <->  an LLM annotator panel) changes nothing
downstream: same decomposition, same calibration, same router.

Two backends ship:

  * ``SklearnEnsembleClassifier`` — a real, offline TF-IDF + bagged logistic
    ensemble. Bootstrap members give the *epistemic* axis (between-model
    disagreement); each member's predict_proba gives the *aleatoric* axis. Doubles
    as a legitimate non-LLM baseline for the paper and as the test/demo backend.
  * ``LLMPanelClassifier`` — wraps a list of ``generate(prompt) -> str`` callables
    (different models / prompts / temperatures) plus a label parser; estimates
    each member's class distribution by self-consistency sampling. This is the
    backend for the headline LLM experiments (Claude / open models).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from .uncertainty import panel_from_label_samples


class BaseTextClassifier:
    """Interface marker. Subclasses set ``label_names`` and implement predict_panel."""

    label_names: List[str]

    @property
    def n_classes(self) -> int:
        return len(self.label_names)

    def predict_panel(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class SklearnEnsembleClassifier(BaseTextClassifier):
    """TF-IDF + bagged multinomial-logistic ensemble (offline, real).

    Parameters
    ----------
    label_names : index -> class name.
    n_models : ensemble size M (bootstrap members) -> the epistemic axis.
    temperature : softmax temperature applied to each member's log-probabilities;
        >1 softens (more aleatoric), <1 sharpens. 1.0 = raw logistic proba.
    """

    def __init__(
        self,
        label_names: List[str],
        n_models: int = 5,
        temperature: float = 1.0,
        max_features: int = 20000,
        seed: int = 0,
    ):
        self.label_names = label_names
        self.n_models = n_models
        self.temperature = temperature
        self.max_features = max_features
        self.seed = seed
        self._vectorizer = None
        self._models: List = []

    def fit(self, texts: Sequence[str], labels: np.ndarray) -> "SklearnEnsembleClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        labels = np.asarray(labels, dtype=int)
        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features, ngram_range=(1, 2), sublinear_tf=True
        )
        X = self._vectorizer.fit_transform(texts)
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        self._models = []
        for m in range(self.n_models):
            boot = rng.choice(n, size=n, replace=True)
            clf = LogisticRegression(
                max_iter=1000, C=1.0, random_state=self.seed + m
            )
            clf.fit(X[boot], labels[boot])
            self._models.append(clf)
        return self

    def _proba_one_model(self, clf, X) -> np.ndarray:
        """Member distribution over the FULL class set, temperature-applied.

        A bootstrap member may not have seen every class; we map its classes_ back
        onto the full K-simplex and renormalise.
        """
        K = self.n_classes
        proba = clf.predict_proba(X)                      # (n, k_seen)
        full = np.full((X.shape[0], K), 1e-9, dtype=float)
        for j, c in enumerate(clf.classes_):
            full[:, int(c)] = proba[:, j]
        if self.temperature != 1.0:
            logp = np.log(np.clip(full, 1e-12, None)) / self.temperature
            full = np.exp(logp - logp.max(axis=1, keepdims=True))
        return full / full.sum(axis=1, keepdims=True)

    def predict_panel(self, texts: Sequence[str]) -> np.ndarray:
        if self._vectorizer is None or not self._models:
            raise RuntimeError("Call fit(...) before predict_panel(...).")
        X = self._vectorizer.transform(texts)
        members = [self._proba_one_model(clf, X) for clf in self._models]  # M x (n,K)
        return np.stack(members, axis=1)                                   # (n, M, K)


class LLMPanelClassifier(BaseTextClassifier):
    """Panel of LLM annotators -> per-member class distributions.

    Parameters
    ----------
    generators : list of ``generate(prompt) -> str``. Each may be a different
        model / provider / temperature (the epistemic axis). Use *diverse*
        backends — near-identical models understate epistemic uncertainty.
    label_parser : ``str -> Optional[int]`` mapping a raw completion to a class
        index (None = unparseable, ignored).
    prompt_template : ``str.format(text=...)`` building the classification prompt.
    n_samples : self-consistency draws per generator (the aleatoric axis).
    """

    def __init__(
        self,
        label_names: List[str],
        generators: Sequence[Callable[[str], str]],
        label_parser: Callable[[str], Optional[int]],
        prompt_template: str,
        n_samples: int = 5,
    ):
        if len(generators) < 1:
            raise ValueError("need >=1 generator")
        self.label_names = label_names
        self.generators = list(generators)
        self.label_parser = label_parser
        self.prompt_template = prompt_template
        self.n_samples = n_samples

    def predict_panel(self, texts: Sequence[str]) -> np.ndarray:
        K = self.n_classes
        all_samples: List[List[List[int]]] = []
        for text in texts:
            prompt = self.prompt_template.format(text=text)
            per_model: List[List[int]] = []
            for gen in self.generators:
                draws: List[int] = []
                for _ in range(self.n_samples):
                    parsed = self.label_parser(gen(prompt))
                    if parsed is not None and 0 <= int(parsed) < K:
                        draws.append(int(parsed))
                per_model.append(draws)
            all_samples.append(per_model)
        return panel_from_label_samples(all_samples, n_classes=K)


def default_label_parser(label_names: List[str]) -> Callable[[str], Optional[int]]:
    """A forgiving parser: matches a class name (or its index) anywhere in the
    completion, case-insensitively. Good enough for instruction-tuned models told
    to answer with one of the pillar names."""
    lowered = [n.lower() for n in label_names]

    def parse(completion: str) -> Optional[int]:
        if completion is None:
            return None
        c = completion.strip().lower()
        for i, name in enumerate(lowered):
            if name in c:
                return i
        for tok in c.replace(".", " ").split():
            if tok.isdigit() and 0 <= int(tok) < len(label_names):
                return int(tok)
        return None

    return parse
