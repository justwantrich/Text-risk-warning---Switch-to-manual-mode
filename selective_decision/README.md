# selective-decision

**Calibrated abstention & human-handoff for high-risk AI decision-making.**

A domain-general framework that answers one question:

> *"When should the AI make a decision, and when should it abstain and defer to a
> human expert?"*

— using **distribution-free uncertainty estimates** and **finite-sample
statistical guarantees**. The framework evaluates a system not by accuracy alone
but by the **coverage** (fraction of cases answered) vs **selective risk** (error
rate among answered cases) trade-off, and produces an *auditable* answer /
review / escalate decision for every case.

It is deliberately assembled from **mature, actively-maintained open-source
components** rather than bespoke algorithms. The scientific core — turning an
arbitrary uncertainty score into a risk-controlling abstention threshold — is a
faithful re-implementation of the published Learn-then-Test / Conformal Risk
Control procedure, not a new invention.

Target domains (all share the same code path):
carbon-price forecasting & carbon-risk management · agricultural/commodity
forecasting (palm oil, energy, metals) · industrial-park carbon management ·
other high-risk economic/operational decisions · LLM textual judgements.

> ### ▶ Primary research direction: contestability-aware selective **ESG-text** classification
>
> The flagship application of this framework is **Direction 3 specialised to ESG
> disclosure classification** (FinanceMTEB/ESG). It is *not* "apply abstention to
> a classifier": ESG labels are **intrinsically contestable**, so the system
> separates *epistemic* uncertainty ("the model doesn't know" → model-review /
> retrieval) from *aleatoric / ambiguity* uncertainty ("the text is genuinely
> contestable" → human adjudication), routes each case under a **distribution-free
> per-pillar guarantee** calibrated against a **human label distribution** rather
> than a single gold label, and honours an explicit **human-escalation budget**.
> See [`docs/RESEARCH_DESIGN_ESG.md`](docs/RESEARCH_DESIGN_ESG.md) for the full
> narrative, research questions, contributions, and experiment plan, and
> [§8 below](#8-esg-text-path-contestability-aware-selective-classification) for
> the code entry points.

---

## 1. The building blocks (real, verifiable provenance)

Every component below is a real project; URLs are its canonical home.

| Concern | Library / method | Repo / source | How we use it |
|---|---|---|---|
| **Conformal prediction intervals** | **MAPIE** (scikit-learn-contrib) | https://github.com/scikit-learn-contrib/MAPIE | Adopt as-is. Split-conformal intervals around any sklearn model; interval **width** = uncertainty score. |
| **Difficulty-normalized / Mondrian conformal** | **crepes** (H. Boström) | https://github.com/henrikbostrom/crepes | Adopt as-is. Heteroscedastic (difficulty-scaled) intervals — the *good* abstention signal. |
| **Risk control / Learn-then-Test** | Angelopoulos et al., *Conformal Risk Control* (ICLR'24) & *Learn then Test* (AoAS'25) | https://github.com/aangelopoulos/conformal-risk · https://arxiv.org/abs/2208.02814 · https://arxiv.org/abs/2110.01052 | **Re-implemented** (Hoeffding–Bentkus bound + fixed-sequence testing) in `abstention.py`, specialised to *selective* risk. |
| **Time-series conformal (no exchangeability)** | **EnbPI / ACI** via MAPIE & Nixtla | https://github.com/hamrel-cxu/EnbPI · https://github.com/Nixtla/statsforecast | Adopt as-is for sequential deployment (`TimeSeriesIntervalModel`). |
| **Semantic Entropy (LLM uncertainty)** | Kuhn et al. 2023; Farquhar et al. *Nature* 2024 | https://github.com/jlko/semantic_uncertainty · https://github.com/IINemo/lm-polygraph | Adopt as-is via **LM-Polygraph** adapter (`uncertainty/llm.py`). |
| **LLM UQ toolbox (20+ estimators)** | **LM-Polygraph** | https://github.com/IINemo/lm-polygraph | Adopt as-is (SemanticEntropy, SAR, DegMat, ...). |
| **Cross-model disagreement (epistemic) + self-consistency (aleatoric)** | standard ensemble UQ | — | Thin model-agnostic wrapper (`CrossModelDisagreement`), works with Anthropic SDK / vLLM / Ollama callables. |
| **Calibration diagnostics** | **netcal** + **uncertainty-toolbox** | https://github.com/EFS-OpenSource/calibration-framework · https://github.com/uncertainty-toolbox/uncertainty-toolbox | Adopt as-is (ECE, miscalibration area), with numpy fallback. |
| **Learnable abstention (RL-tuned thresholds)** | Tayebati et al., *Learning Conformal Abstention Policies* (ACML'25) | https://github.com/sinatayebati/vlm-uncertainty | Reference for the optional RL extension (see §6). |
| **Forecasting backbones** | Nixtla **statsforecast / mlforecast** | https://github.com/Nixtla/statsforecast | Optional drop-in point forecasters (ARIMA/ETS/ML) with built-in conformal PIs. |

### Adopt as-is vs. customise — the decision

- **Adopt without modification:** MAPIE, crepes, LM-Polygraph, netcal,
  uncertainty-toolbox, Nixtla. These are the data→uncertainty-score stages.
  They are mature, tested, and there is no reason to re-implement them.
- **Re-implement (deliberately):** only the **selective-risk controller**
  (`abstention.py`). The published `conformal-risk` code controls *marginal*
  monotone risks; selective prediction needs the risk conditioned on the
  *accepted* set, which is a small but real specialisation. We follow the same
  HB-bound + LtT machinery so it stays faithful and citable.
- **Thin glue we wrote:** `routing.py` (3-way answer/review/escalate + audit
  records), `pipeline.py` (orchestration), `evaluation/` (risk-coverage, AURC).
  This is integration code, not new algorithms.

---

## 2. Architecture

```
                        ┌──────────────────────────────────────────────┐
                        │            UNCERTAINTY MODELS                 │
   domain data ───────► │  regression/forecasting:  MAPIE / crepes      │
   (X, y)               │  time series:             EnbPI / ACI (MAPIE) │
                        │  LLM text:                LM-Polygraph (SE)    │
                        │  ensemble:                CrossModelDisagree   │
                        └───────────────┬──────────────────────────────┘
                                        │  uncertainty_score(x)  (higher = less sure)
                                        ▼
   held-out          ┌───────────────────────────────────────────────┐
   calibration  ───► │  SelectiveRiskController   (abstention.py)      │
   (scores,          │  Learn-then-Test + Hoeffding–Bentkus bound      │
    losses)          │  → AbstentionPolicy: λ* s.t.                     │
                     │     P[ selective_risk ≤ α ] ≥ 1 − δ              │
                     └───────────────┬───────────────────────────────┘
                                     │  λ* (certified threshold)
                                     ▼
   new cases     ┌──────────────────────────────────────────────────┐
   (scores,  ──► │  DecisionRouter (routing.py)                       │
    preds)       │  score ≤ λ*·(1−m) → ANSWER                         │
                 │  λ*·(1−m) < score ≤ λ* → REVIEW (audited)          │
                 │  score > λ* → ESCALATE to human expert             │
                 └───────────────┬──────────────────────────────────┘
                                 │  DecisionRecords (+ audit JSONL)
                                 ▼
                 ┌──────────────────────────────────────────────────┐
                 │  Evaluation (evaluation/)                          │
                 │  risk-coverage curve · AURC · calibration metrics │
                 └──────────────────────────────────────────────────┘
```

**Module interaction (data flow):**

1. An **uncertainty model** exposes a uniform contract: `uncertainty_score(X)`
   (and optionally `predict` / `interval`). Swapping carbon ⇄ palm-oil ⇄ LLM
   means swapping *only this object*.
2. On a **held-out calibration set** you compute scores and the realised
   per-case **loss** (e.g. `absolute_error_loss(y, ŷ, tol)`). The
   `SelectiveRiskController` runs Learn-then-Test over a threshold grid and
   returns a **certified** `AbstentionPolicy` (the largest λ whose selective
   risk is provably ≤ α at confidence 1−δ).
3. The `DecisionRouter` applies that frozen policy to **new cases**, emitting an
   auditable `DecisionRecord` (answer / review / escalate) per case.
4. `evaluation/` produces the **risk-coverage curve** and **AURC** for reporting,
   plus calibration diagnostics — the metrics that matter for selective systems.

---

## 3. Install & run

```bash
pip install -r requirements.txt          # core + MAPIE + crepes (recommended)
# minimal core only (numpy/scipy/sklearn) also works — demos degrade gracefully

# end-to-end carbon-price decision demo (self-contained, synthetic data):
python examples/carbon_price_forecast.py

# LLM numeric-judgement demo (offline mock generators):
python examples/llm_decision_demo.py

# statistical-contract tests:
pytest -q
```

Expected carbon-demo output (≈): policy **CERTIFIED**, answers ~65% of cases at
~9% realised out-of-sample selective risk (under the 10% budget), escalates the
hardest ~35% to a human — i.e. the guarantee holds on unseen data.

---

## 4. Using it on your own problem

```python
from selective_decision import SelectiveDecisionPipeline, absolute_error_loss
from selective_decision.uncertainty import CrepesNormalizedModel
from sklearn.ensemble import GradientBoostingRegressor

model = CrepesNormalizedModel(GradientBoostingRegressor(), confidence=0.9)
model.fit(X_train, y_train, X_calib, y_calib)

pipe = SelectiveDecisionPipeline(
    uncertainty_model=model,
    loss_fn=absolute_error_loss,
    alpha=0.10,        # at most 10% bad decisions among answered cases
    delta=0.05,        # at 95% confidence
    review_margin=0.15 # soft audited band below the hard escalation cutoff
)

report = pipe.run(
    calib_scores=model.uncertainty_score(X_calib),
    calib_losses=absolute_error_loss(y_calib, model.predict(X_calib), tol=1.0),
    test_scores=model.uncertainty_score(X_test),
    test_predictions=list(model.predict(X_test)),
)
print(report)                       # policy + AURC + routing counts
report.save_audit_log("audit.jsonl")
```

To target an **LLM** decision instead, swap `model` for
`LMPolygraphSemanticEntropy(...)` or `CrossModelDisagreement(...)` from
`selective_decision.uncertainty.llm` — nothing else changes.

---

## 5. Experiments (baselines + ablations + validity study)

The publication experiment suite lives in [`experiments/`](experiments/README_experiments.md):
baseline comparison, the headline **validity study** (does realized risk exceed α
more than δ of the time?), and five ablations (uncertainty score, concentration
bound, and α/δ/n_calib sweeps), across synthetic + two real datasets.

```bash
python -m experiments.run_all            # writes tables (.csv) + figures (.png) to experiments/results/
python -m experiments.run_all --quick    # fast smoke test
```

Headline (synthetic, α=0.10, δ=0.05, 200 trials): **LtT is the only valid method**
(3% violation), while the empirical-quantile plug-in violates **45%** of the time;
at matched coverage, random abstention has risk 0.30 vs LtT's 0.06 — the
uncertainty score, not the abstention, is what controls risk. See
[experiments/README_experiments.md](experiments/README_experiments.md) for the full
tables.

## 6. What is guaranteed (and the key assumption)

The controller certifies, on held-out calibration data:

> P[ selective_risk(accepted set) ≤ α ] ≥ 1 − δ

via the Hoeffding–Bentkus upper confidence bound and fixed-sequence (Learn-then-
Test) thresholding. **Assumption: exchangeability** of calibration and test data.
On a true sequential series with persistent regime shifts this can be violated —
the carbon demo prints a note about this and the framework ships
`TimeSeriesIntervalModel` (MAPIE EnbPI/ACI) which provides distribution-free
coverage *without* exchangeability for the sequential setting.

---

## 7. Optional extension: RL-tuned (adaptive) thresholds

The static λ* can be replaced by a learned, context-adaptive policy following
*Learning Conformal Abstention Policies* (ACML'25,
https://github.com/sinatayebati/vlm-uncertainty). The clean integration point is
`SelectiveRiskController`: keep the HB certification as a *constraint/reward
shaping* term so the RL policy maximises coverage while the risk guarantee is
preserved. This is intentionally **not** enabled by default — the static
controller is simpler, fully reproducible, and already publishable.

---

## 8. ESG-text path: contestability-aware selective classification

The primary research direction. Reframes ESG classification as a *contestable
decision* problem and adds, on top of the shared risk-control core:

| Concept | Module |
|---|---|
| ESG data loader (FinanceMTEB/ESG, local CSV) | `selective_decision/esg/data.py` |
| Epistemic/aleatoric decomposition (BALD over a model panel) | `selective_decision/esg/uncertainty.py` |
| Classifier backends — offline sklearn ensemble **and** LLM annotator panel | `selective_decision/esg/classifier.py` |
| Human label distribution `q(y\|x)` + contestability loss + validity report | `selective_decision/esg/contestability.py` |
| Similar-case retrieval / historical case memory | `selective_decision/esg/retrieval.py` |
| Per-pillar (Mondrian) Learn-then-Test guarantees | `GroupwiseSelectiveRiskController` (`abstention.py`) |
| Budget-constrained 3-way router (answer / model-review / human-adjudicate) | `ContestabilityRouter` (`routing.py`) |
| End-to-end orchestration | `selective_decision/esg/pipeline.py` |

```bash
# offline end-to-end on the real ESG data (no LLM keys; sklearn ensemble backend):
python examples/esg_selective_decision_demo.py

# the ESG experiment suite (validity · routing efficiency · escalation validity):
python -m experiments.run_esg            # --quick for a smoke run
```

Swapping the offline `SklearnEnsembleClassifier` for `LLMPanelClassifier` (a list
of `generate(prompt) -> str` callables — Claude / open models) reproduces the
headline LLM results with **no other code change**. The contestability target
`q(y|x)` is, on released data, a proxy from a *separate* annotator panel; the
paper validates it on a human multi-annotated subset (see design doc §8).

**What the offline demo shows** (α=0.20, δ=0.05, escalate ≤ 15%): per-pillar
certification where the data supports it (e.g. *non-esg* selective risk ≈0.07,
*social* ≈0.10), fail-safe full escalation of pillars too rare/hard to certify
(*governance* has < `min_group_size` calibration samples), and — the headline —
at *matched* selective risk, contestability-aware routing sends **~60% fewer
cases to human experts** than magnitude abstention, with the escalated set
provably the *contested* set (mean contestability ~0.51 vs ~0.18 for answered).

## 9. References

- Angelopoulos, Bates, Fisch, Lei, Schuster. *Conformal Risk Control.* ICLR 2024. arXiv:2208.02814
- Angelopoulos, Bates, Candès, Jordan, Lei. *Learn then Test.* Annals of Applied Statistics 2025. arXiv:2110.01052
- Bates, Angelopoulos, Lei, Malik, Jordan. *Distribution-Free, Risk-Controlling Prediction Sets.* JACM 2021.
- Kuhn, Gal, Farquhar. *Semantic Uncertainty.* ICLR 2023.
- Farquhar, Kuhn, Kossen, Gal. *Detecting hallucinations using semantic entropy.* Nature 2024.
- Xu, Xie. *Conformal prediction for time series (EnbPI).* IEEE TPAMI 2023.
- Tayebati et al. *Learning Conformal Abstention Policies.* ACML 2025. arXiv:2502.06884
- Fadeeva et al. *LM-Polygraph.* EMNLP 2023 (demo) / TACL 2025 (benchmark).
- Taquet et al. *MAPIE.* arXiv:2207.12274 · Boström. *crepes.* COPA 2022/2024.
- Houlsby, Huszár, Ghahramani, Lengyel. *Bayesian Active Learning (BALD).* 2011. arXiv:1112.5745
- Depeweg, Hernández-Lobato, Doshi-Velez, Udluft. *Decomposition of Uncertainty in Bayesian Deep Learning.* ICML 2018.
- Kendall, Gal. *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS 2017.
- El-Yaniv, Wiener. *On the Foundations of Noise-free Selective Classification.* JMLR 2010.
