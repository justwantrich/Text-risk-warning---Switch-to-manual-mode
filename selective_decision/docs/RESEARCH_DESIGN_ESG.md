# Contestability-Aware Selective ESG Classification

*Research design & paper skeleton for Direction 3 (uncertainty-aware abstention &
human handoff), specialised to ESG-text decision-making.*

---

## 1. One-paragraph thesis

ESG disclosure classification is not a problem with objectively correct labels:
the same sentence can be reasonably classified differently by different expert
annotators (Environmental vs Social vs Governance overlap; ESG vs non-ESG
materiality judgements). A deployable, regulator-facing system must therefore
not only decide **whether** to defer a case, but **why** it is deferring and **to
whom**. We separate *epistemic* uncertainty ("the model does not know" —
resolvable by a better model / a retrieved precedent) from *aleatoric /
ambiguity* uncertainty ("the text is genuinely contestable" — resolvable only by
a human with authority to adjudicate), and use that separation to route each
case under a **distribution-free finite-sample guarantee** on the selective error
rate, calibrated against a **distribution of human labels** rather than a single
gold label.

## 2. Why ESG-text, not numerical forecasting

A point forecast has an objectively correct value you merely estimate poorly;
abstaining from it is awkward (you still owe a number). An ESG label is often
*intrinsically* contestable, which makes abstention decision-theoretically
*justified*. That asymmetry is the scientific opening, and forecasting cannot
supply it. ESG-text also rides the 2025–2026 regulatory wave (CSRD, ISSB, SEC
climate disclosure, EU AI Act high-risk systems) that makes the
auditable-handoff framing real rather than rhetorical.

## 3. Problem formulation

Let `x` be a disclosure span and `y in {E, S, G, non-ESG}`. Instead of a single
gold label we posit a **human label distribution** `q(y | x)` (the distribution
of labels a panel of qualified annotators would assign). Standard accuracy uses
`1[ y_hat != y_gold ]`; we use a **contestability-aware loss**

    L_soft(x, y_hat) = 1 - q(y_hat | x)     in [0, 1]

so that predicting the plurality label in a *contested* case still incurs
calibrated residual loss, while predicting it in a *consensus* case incurs ~0.
A system emits, per case, one of three actions:

    ANSWER            -- emit the model label (selective risk certified <= alpha)
    MODEL_REVIEW      -- epistemic-dominated: retrieve precedents / flag for
                         active learning; a better model could resolve it
    HUMAN_ADJUDICATE  -- aleatoric-dominated: genuinely contestable; escalate to a
                         human with the conflicting interpretations surfaced

subject to (i) a per-pillar certified selective-risk guarantee and (ii) a human
escalation budget `B` (escalate at most `B` fraction of cases).

## 4. Uncertainty decomposition (the methodological core)

We estimate, for each `x`, a panel of predictive distributions
`{p_m(y | x)}_{m=1..M}` over the `K` classes — each `m` is a different model,
prompt, or temperature, with within-`m` distribution estimated by
self-consistency sampling. The information-theoretic (BALD / Depeweg) split is:

    total      H_tot(x) = H( (1/M) sum_m p_m )                 (predictive entropy)
    aleatoric  H_alea(x) = (1/M) sum_m H( p_m )                (expected entropy)
    epistemic  I(x)      = H_tot(x) - H_alea(x)                (mutual information)

Interpretation tied to routing:

  * **High aleatoric, low epistemic** -> the panel *consistently spreads* across
    labels -> genuine contestability -> `HUMAN_ADJUDICATE`.
  * **High epistemic** -> the panel *confidently disagrees* -> knowledge gap ->
    `MODEL_REVIEW` (retrieval-augmented retry / active-learning candidate).
  * **Low both** -> `ANSWER`.

For free-text rationales this generalises to **semantic entropy** (cluster
sampled answers by meaning with an NLI model, then take entropy over clusters,
Farquhar et al., *Nature* 2024). For discrete labels the meaning-clusters are the
classes, so semantic entropy reduces to the label-distribution entropy above —
we implement that and leave the NLI generalisation as a documented hook.

## 5. Risk control (the guarantee)

We reuse the existing Learn-then-Test / HB-bound `SelectiveRiskController`
unchanged for the math, and add a **groupwise (Mondrian)** wrapper that certifies
a *separate* threshold per ESG pillar:

    for each pillar g:   P[ selective_risk_g(accepted) <= alpha_g ] >= 1 - delta

This is the "domain-specific calibration layer" with real teeth — materiality and
contestability differ by pillar, so each pillar earns its own certified operating
point. The total-uncertainty score sets the ANSWER threshold; the
epistemic-fraction `I(x) / H_tot(x)` then splits the deferred region into
MODEL_REVIEW vs HUMAN_ADJUDICATE, with the split point tuned to satisfy the
escalation budget `B`.

## 6. Mechanisms — and why each is included (not a kitchen sink)

| Module | Maps to contribution | Cut criterion |
|---|---|---|
| Self-consistency / semantic entropy (aleatoric) | C2 decomposition | never — it is the contestability axis |
| Cross-model disagreement (epistemic) | C2 decomposition | never — it is the knowledge-gap axis |
| Per-pillar Mondrian Learn-then-Test | C2 guarantee | never — cheap, gives per-pillar validity |
| Budget-constrained HITL router | C2 routing | never — turns HITL into an optimisation |
| Similar-case retrieval / case memory | C3 deployment + conditional calibration | cut if it becomes a RAG paper |
| Human-label-distribution loss | C1 formulation | never — the conceptual core |
| RL-tuned thresholds | — | deferred to future work |

## 7. Experiments (to run on the user's machine — not here)

1. **Headline validity** (the C2 claim): does realised per-pillar selective risk
   exceed `alpha` more than `delta` of the time? Compare LtT vs empirical-quantile
   plug-in across many seeds. (Mirrors the existing carbon validity study.)
2. **Routing efficiency** (the C3 claim): at matched selective risk, expert
   escalation rate of *contestability-aware* routing vs *uncertainty-magnitude*
   abstention (single-score baseline). Expect lower escalation for equal risk.
3. **Escalation-set validity** (the key C3 claim): mean annotator/panel
   disagreement in the `HUMAN_ADJUDICATE` set vs the `ANSWER` set — the escalated
   set should be the genuinely contested set, not merely the low-confidence set.
4. **Decomposition ablation**: total-only abstention vs decomposed routing; and
   epistemic-only vs aleatoric-only routing targets.
5. **Pillar ablation**: pooled vs Mondrian (per-pillar) risk control — show pooled
   under-covers some pillars.
6. **Backbone ablation**: sklearn TF-IDF ensemble (offline baseline) vs LLM panel
   (Claude / open models) as the classifier backend — the pipeline is identical.

## 8. Honest limitations to pre-empt reviewers

* `q(y | x)` is, in the released data, a **proxy** built from an LLM annotator
  panel. The paper must validate it on a human multi-annotated subset (even a few
  hundred items). State this plainly; it is the single biggest threat to validity
  and also a contribution if done well.
* Exchangeability is assumed by the HB bound; disclosure language drifts across
  reporting years. Note the time-series conformal fallback already in the repo.
* LLM-as-annotator panels share biases; epistemic disagreement across *similar*
  models understates true epistemic uncertainty. Use diverse backends.

## 9. Mapping to the code

| Paper concept | Module |
|---|---|
| `q(y\|x)` panel + soft loss | `selective_decision/esg/contestability.py` |
| Epistemic/aleatoric decomposition | `selective_decision/esg/uncertainty.py` |
| Classifier backends (sklearn / LLM panel) | `selective_decision/esg/classifier.py` |
| Case memory / similar-case retrieval | `selective_decision/esg/retrieval.py` |
| Per-pillar Mondrian risk control | `GroupwiseSelectiveRiskController` (`abstention.py`) |
| 3-action contestability router | `ContestabilityRouter` (`routing.py`) |
| End-to-end orchestration | `selective_decision/esg/pipeline.py` |
| ESG data loader | `selective_decision/esg/data.py` |
| Offline end-to-end demo | `examples/esg_selective_decision_demo.py` |
| Experiment scaffolding | `experiments/run_esg.py`, `experiments/esg_datasets.py` |
