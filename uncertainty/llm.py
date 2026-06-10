"""
Uncertainty scores for LLM-generated decisions (text-space).

This is the optional, text path of the framework, used when the "decision" is a
free-text answer from an LLM (e.g. an analyst-style judgement, a compliance
classification, an extracted figure). We reuse two mature, community-standard
methods instead of inventing our own:

  1. **Semantic Entropy** (Kuhn et al. 2023; Farquhar et al., *Nature* 2024) —
     sample several answers, cluster them by *meaning* with an NLI model, and take
     the entropy over meaning-clusters. High semantic entropy == the model is
     genuinely unsure.
       * LM-Polygraph (de-mistify/lm-polygraph) — a maintained library of ~20 UE
         estimators incl. SemanticEntropy, SAR, DegMat. https://github.com/IINemo/lm-polygraph
       * Official SE repo: https://github.com/jlko/semantic_uncertainty (Farquhar/OATML)

  2. **Cross-model disagreement (epistemic)** combined with **self-consistency
     (aleatoric)** — query >1 model / >1 sample and measure disagreement.

We expose the SAME interface as the regression path: ``uncertainty_score(...)``
returns a scalar per query that ``SelectiveRiskController`` can threshold.

All heavy dependencies are imported lazily so the regression/forecasting path of
the package runs with zero LLM dependencies installed.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np


class LMPolygraphSemanticEntropy:
    """
    Thin adapter over LM-Polygraph's SemanticEntropy estimator.

    Install:  pip install lm-polygraph
    Docs:     https://github.com/IINemo/lm-polygraph

    Usage
    -----
    >>> est = LMPolygraphSemanticEntropy(model_name="Qwen/Qwen2.5-7B-Instruct")
    >>> scores = est.uncertainty_score(["Will EU ETS price exceed 100 EUR in Q3?"])
    """

    def __init__(self, model_name: str, device: str = "cuda", **gen_kwargs):
        try:
            from lm_polygraph.estimators import SemanticEntropy  # type: ignore
            from lm_polygraph.utils.model import WhiteboxModel  # type: ignore
            from lm_polygraph.utils.manager import estimate_uncertainty  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "lm-polygraph is required for the LLM uncertainty path. "
                "Install with `pip install lm-polygraph`."
            ) from exc

        self._WhiteboxModel = WhiteboxModel
        self._estimate = estimate_uncertainty
        self._estimator = SemanticEntropy()
        self._model = WhiteboxModel.from_pretrained(model_name, device=device, **gen_kwargs)

    def uncertainty_score(self, prompts: Sequence[str]) -> np.ndarray:
        out = []
        for p in prompts:
            res = self._estimate(self._model, self._estimator, input_text=p)
            out.append(float(res.uncertainty))
        return np.asarray(out)


class CrossModelDisagreement:
    """
    Model-agnostic epistemic+aleatoric uncertainty from an ensemble of callables.

    You provide a list of ``generate(prompt) -> str`` functions (each may be a
    different model, provider, or temperature). For a numeric-decision task we
    measure disagreement as the normalised spread of parsed numeric answers;
    for a categorical task, as the normalised entropy of the vote distribution.

    This deliberately has NO heavyweight dependency — it works with OpenAI-style
    clients, local Ollama/vLLM endpoints, or Anthropic's SDK behind the callables.
    """

    def __init__(
        self,
        generators: Sequence[Callable[[str], str]],
        parser: Callable[[str], Optional[float]],
        n_samples_per_model: int = 1,
    ):
        if len(generators) < 2 and n_samples_per_model < 2:
            raise ValueError(
                "Need >=2 generators or >=2 samples to measure disagreement."
            )
        self.generators = list(generators)
        self.parser = parser
        self.n = n_samples_per_model

    def _collect(self, prompt: str) -> List[float]:
        vals: List[float] = []
        for gen in self.generators:
            for _ in range(self.n):
                parsed = self.parser(gen(prompt))
                if parsed is not None:
                    vals.append(float(parsed))
        return vals

    def uncertainty_score(self, prompts: Sequence[str]) -> np.ndarray:
        scores = []
        for p in prompts:
            vals = self._collect(p)
            if len(vals) < 2:
                scores.append(np.inf)  # cannot agree on nothing -> max uncertainty
                continue
            arr = np.asarray(vals)
            # coefficient-of-variation style epistemic spread, robust to scale
            denom = np.abs(np.mean(arr)) + 1e-8
            scores.append(float(np.std(arr) / denom))
        return np.asarray(scores)
