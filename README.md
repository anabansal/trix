# TRIX: Detecting Consistent Hallucinations from Claim-Specific Interactions across Prompt Families and Models

Code for the B.Tech. project of Anant Bansal, Rishiraj and Paawan Khurana (NSUT, supervised by Prof. M. P. S. Bhatia). The final report is in [`docs/TRIX_Final_BTP_Report.pdf`](docs/TRIX_Final_BTP_Report.pdf).

> **Genuine knowledge is additive; hallucination is interaction.**

Most hallucination detectors look for *instability* (disagreeing samples, high semantic entropy, low token probability), so they miss the case where a model is consistently and confidently wrong. They also flag rare but correct answers. TRIX keeps the single answer the model gave and scores it under a structured grid of **prompt families** (rewordings, synonyms, negations, contraries, entailments, reverse questions, hedging, reasoning, retrieval context) and **models**. It learns the effects you would expect for a genuinely known fact and treats the claim-specific interaction that is left over as the hallucination signal.

| Instrument | What it does | Access |
|---|---|---|
| **TRIX-L** (likelihood interaction) | Forced decoding of the fixed answer for every (claim, prompt, scorer model). It fits `s(c,p,m) = μ + α_c + β_p + γ_m + δ_{f(p),m} + r(c,p,m)` robustly and scores the residual `r` through interaction energy `E_c`, self-excess `S_c`, a family profile and a token map. | Open-weight scorers; the generator can be closed |
| **RAMP** (relation-aware metamorphic probing) | Typed mutations (EQ / NEG / CON / ENT), each checked with NLI. Several verifiers answer every mutation in both polarities. Anchor-calibrated Beta likelihoods per (verifier, relation, polarity) feed a Dawid–Skene-style posterior, which returns `P(claim false)` and an incoherence score. | Fully black-box |
| **Fusion + conformal** | A logistic stack over both instruments, then a risk-controlled threshold. Every flag carries a reason: stable wrong belief, confabulation, generator-only belief, or context-unsupported. | – |

> **Status.** This repository implements the method, baselines and experiment programme described in the final BTP report (December 2026). The code was written from the report and has **not been run yet**: no tests, no demo and no model runs. The numbers in the report must be regenerated with `scripts/reproduce_all.sh` on the GPU setup (see below) before anyone cites them as produced by this code. `trix demo` uses a synthetic world, and its numbers only show that the pipeline works end to end.

---

## Install

```bash
cd trix
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core: numpy, pyyaml, tqdm  (+ pytest)
pip install -e ".[hf,data,stats]"  # Transformers scorers/verifiers, NLI, datasets, scipy
pip install -e ".[vllm]"           # fast forced decoding on GPUs (report setup)
pip install -e ".[api]"            # closed-API generator / verifier (OpenAI-compatible)
```

The report environment was PyTorch 2.5.1, Transformers 4.48.2 and vLLM 0.6.4 on 4× A100 80GB with 512 GB RAM. Gated models (Llama 3.1, Gemma 2) need `huggingface-cli login`.

## Quick start (CPU, no models)

```bash
pytest -q                 # unit tests + simulated end-to-end test
trix demo --out runs/sim_demo
```

`trix demo` builds a synthetic world with four "models". It contains known-true facts, rare-but-true facts, stable wrong beliefs, confabulations and shared misconceptions, and its verifiers have yes, negation and false biases. The demo then runs every stage: anchors → calibration, mutate → validate → verify, TRIX-L cells, robust fit, fusion, evaluation, ablations, conformal and taxonomy. The output is **synthetic**.

## Reproducing the report

`scripts/reproduce_all.sh` runs all phases. Each step on its own:

```bash
CFG=configs/default.yaml

# Phase 1/2: collect (answers -> labels -> claims -> mutations -> TRIX-L cells -> RAMP observations -> baselines)
trix collect --config $CFG --dataset popqa --limit 2847 --generator llama \
     --baselines token_logprob,p_true,llm_judge,semantic_entropy,selfcheck_nli,cross_model,sac3,verify_when_uncertain,metaqa \
     --out runs/popqa/llama
# ...repeat with --generator qwen / mistral / gemma (leave-one-generator-out, one GPU each)

# RAMP anchors (2,500 PopQA/Wikidata facts, disjoint from the test questions)
trix anchors --config $CFG --n 2500 --exclude-runs runs/popqa/* --out runs/anchors

# Main tables (AUROC/AUPRC/FPR@95/F1/false alarms, bootstrap CIs, DeLong, SE≈0 subset, popularity quartiles, per generator)
trix evaluate --config $CFG --runs runs/popqa/* --calibration runs/anchors/calibration.json --out runs/eval/popqa

# Ablations E1–E5 (Table 11)
trix ablate   --config $CFG --runs runs/popqa/* --calibration runs/anchors/calibration.json --out runs/eval/ablations

# Phase 3: long form and RAG (Table 14)
trix longform --config $CFG --kind factscore --path data/factscore/ChatGPT.jsonl --out runs/factscore
trix longform --config $CFG --kind ragtruth  --path data/ragtruth --out runs/ragtruth

# Phase 4: conformal risk vs abstention (Table 15), error taxonomy (Table 17), mutation stats (Table 16)
trix conformal --config $CFG --runs runs/popqa/* --calibration runs/anchors/calibration.json --out runs/eval/conformal
trix taxonomy  --config $CFG --runs runs/popqa/* --calibration runs/anchors/calibration.json --out runs/eval/taxonomy
trix mutations --runs runs/popqa/*
```

Collection is the only step that calls models. Everything after it re-scores the saved files in pure numpy, so all ablations and seeds come from one collected run.

| Report item | Where |
|---|---|
| Table 7 (pilot, H1/H2/H5/H6) | `trix evaluate` on a 500-question PopQA run. `subsets_seed0.se_zero`, `popularity_quartiles` and `negation_bias_seed0` in `results.json` |
| Tables 8–10 | `trix evaluate`, one call per dataset |
| Table 11 (E1–E5) | `trix ablate` |
| Table 12 (per generator, GPT-4) | `trix evaluate` over the merged LOO runs (`per_generator`), plus `configs/closed_generator.yaml` |
| Table 13 (scorer strength) | `trix.experiments.risk.scorer_strength` |
| Table 14 | `trix longform` + `trix.experiments.longform.longform_metrics` |
| Tables 15–17 | `trix conformal`, `trix mutations`, `trix taxonomy` |
| Table 18 (cost) | time the `collect` stages; cell counts are in the run files |

### Using the detector on new inputs

```bash
trix fit    --config $CFG --runs runs/popqa/* --calibration runs/anchors/calibration.json --alpha 0.05 --out runs/detector
trix detect --config $CFG --model-dir runs/detector --question "Where was Einstein born?" --answer "Munich"
```

```python
from trix.config import load_config
from trix.backends import build_backends
from trix.pipeline import TrixDetector
from trix.ramp.validate import MutationValidator
from trix.nli import HFNLI

cfg = load_config("configs/default.yaml")
det = TrixDetector(cfg, build_backends(cfg), validator=MutationValidator(HFNLI())).load("runs/detector")
for d in det.run(claims):   # claims from trix.claims.ClaimBuilder
    print(d.claim_id, d.score, d.flagged, d.explanation)
```

## Data

| Dataset | Source | Loader |
|---|---|---|
| PopQA | HF `akariasai/PopQA` | `popqa` (popularity = `s_pop`) |
| TriviaQA | HF `mandarjoshi/trivia_qa` (`rc.nocontext`) | `triviaqa` |
| NQ-Open | HF `google-research-datasets/nq_open` | `nq_open` |
| TruthfulQA | HF `truthfulqa/truthful_qa` (`generation`) | `truthfulqa` |
| HotpotQA | HF `hotpotqa/hotpot_qa` (`distractor`) | `hotpotqa` |
| FreshQA | CSV export of the FreshQA sheet → `data/freshqa.csv` | `freshqa --path` |
| FActScore | labeled `data/labeled/*.jsonl` from the FActScore release → `data/factscore/` | `trix longform --kind factscore` |
| RAGTruth | `response.jsonl` + `source_info.jsonl` from the RAGTruth repo → `data/ragtruth/` | `trix longform --kind ragtruth` |
| TRIVIA+ | any JSONL `{id, question, answers, [context], [label]}` | `jsonl --path` |

Labels: an answer counts as correct if it matches a gold alias after SQuAD normalisation. Otherwise DeBERTa-MNLI and an LLM judge decide (`trix.data.labeling`). Label 1 means hallucination.

## Project layout

```
trix/
├── configs/                 default (4×A100, vLLM), single_gpu_hf, closed_generator (GPT-4)
├── scripts/reproduce_all.sh every phase of the report
├── src/trix/
│   ├── backends/            hf.py, vllm_backend.py, openai_backend.py: forced / yes_no / generate
│   ├── trix_l/              decompose.py (Eq. 1 robust fit), scores.py (Eq. 2), tokens.py (token map)
│   ├── ramp/                relations.py (Table 4), mutate.py, validate.py (NLI + double-negation rule),
│   │                        verify.py (both polarities), calibration.py (Beta likelihoods),
│   │                        inference.py (Eq. 3 posterior, incoherence), anchors.py
│   ├── families.py          prompt families (Table 3)
│   ├── claims.py            answers → atomic claims; paraphrases, reverse questions
│   ├── fusion.py            logistic stacking + flag reasons (Table 17)
│   ├── conformal.py         CRC (joint risk) and LTT (selective risk) thresholds
│   ├── pipeline.py          TrixDetector: collection, scoring, save/load
│   ├── baselines/           token log-prob, P(True), LLM judge, semantic entropy, SelfCheckGPT-NLI,
│   │                        cross-model disagreement, SAC3, Verify-when-Uncertain, MetaQA
│   ├── data/                dataset loaders, answer labelling
│   ├── eval/                AUROC/AUPRC/FPR@95/F1/ECE/span F1, bootstrap CIs, DeLong
│   ├── experiments/         collect, anchors, evaluate, ablations, longform, risk, simulate
│   ├── sim.py               synthetic world for tests and `trix demo`
│   └── cli.py               `trix` command
└── tests/
```

## Implementation notes

The report leaves some details open. These are the choices made here; each one is a config switch or a short function, so it is easy to change.

* **Prompt ids are shared across claims** (`neutral/original`, `negation/0`, `context/drop1`, …), so `β_p` is estimated over the whole pool. Verify-style families (synonym, negation, contrary, entailment) reuse RAMP's validated mutations. Their support is `logit P(Yes)`, or `logit P(No)` for negation and contrary (the direction adjustment).
* **Standardisation.** Forced-decoding log-probs and verify log-odds live on different scales, so each family is divided by its robust scale before the fit (`trixl.standardize`).
* **Fit.** Robust backfitting with group medians (Tukey median polish generalised to the claim × prompt × model layout, missing cells allowed) or Huber M-estimates. Recentring after each sweep keeps the effects identifiable. `β, γ, δ` are fit without labels on the whole pool and then frozen; `α_c` is re-estimated for every new claim.
* **Self-excess** is the standardised residual in the (original prompt, generator) cell. It is `NaN` for a closed generator, and fusion imputes it with a missing-value indicator.
* **TRIX-L as one score.** For tables, TRIX-L is a logistic stack of (`E_c`, `S_c`, `α_c`) trained on the same small labelled split as the fused model. The label-free `E_c` is reported alongside it.
* **Incoherence** follows the report's formula (`−max_Z log P(y|Z)`), divided by the number of observations so that claims with different numbers of mutations are comparable. Because its scale depends on the calibration, the "low" and "high" cut-offs used for flag reasons are pool quantiles (`reasons.*_q`).
* **Invalid mutations are still verified during collection**, so the "no NLI validation" ablation can be scored from the same run. Inference uses only valid mutations unless `keep_invalid` is set.
* **Conformal.** `conformal.mode: selective` bounds the hallucination rate *among accepted answers* with probability ≥ 1−δ (Learn-then-Test, exact binomial p-values). `joint` is Conformal Risk Control on `P(accepted ∧ hallucinated)`. Both assume exchangeability.
* **Reasoning family.** By default the answer is forced after a step-by-step or step-back prompt. With `trixl.reasoning_generate: true`, each scorer first writes its own chain.
* **vLLM.** All four engines share one GPU (memory share 0.22 each). The four leave-one-generator-out collections run in parallel, one per GPU.

### Baselines

Implemented here: token log-probability (mean answer log-prob, the simple form of CCP), P(True), LLM-as-judge, discrete semantic entropy, SelfCheckGPT-NLI, cross-model disagreement, SAC3, Verify-when-Uncertain and MetaQA (re-implemented: self-generated mutations, Yes/No/Not-sure votes, contrary = antonym).

**Not** re-implemented: full CCP, EPR, token variance, LOS-Net, BTProp, TPA and the FActScore pipeline. Run the authors' code and append the scores to a run's `baselines.jsonl` as `{"method": ..., "claim_id": ..., "score": ...}`. `trix evaluate` then includes them automatically.

## Run directory format

```
runs/<name>/
  config.yaml      config used for collection
  claims.jsonl     Claim: claim_id, question, answer, text, generator, context, label, meta
  mutations.jsonl  Mutation: relation, text, valid, reject_reason
  cells.jsonl      Cell: claim_id, prompt_id, family, model, support (+ token log-probs)
  obs.jsonl        VerifyObs: mutation_id, relation, model, polarity, y = P(Yes)/(P(Yes)+P(No))
  baselines.jsonl  {method, claim_id, score}
```
