#!/usr/bin/env bash
# Reproduce every phase of the report on 4x A100 80GB.
# Usage: bash scripts/reproduce_all.sh  [RUNS=runs] [DATA=data]
# Long-form / RAG / FreshQA need local files (see README "Data").
set -euo pipefail

RUNS=${RUNS:-runs}
DATA=${DATA:-data}
CFG=configs/default.yaml
BASELINES=token_logprob,p_true,llm_judge,semantic_entropy,selfcheck_nli,cross_model,sac3,verify_when_uncertain,metaqa
GENERATORS=(llama qwen mistral gemma)

collect_dataset () {  # $1 dataset name, $2 limit, extra args...
  local ds=$1 limit=$2; shift 2
  for i in "${!GENERATORS[@]}"; do
    g=${GENERATORS[$i]}
    CUDA_VISIBLE_DEVICES=$i trix collect --config "$CFG" --dataset "$ds" --limit "$limit" --generator "$g" \
      --baselines "$BASELINES" --out "$RUNS/$ds/$g" "$@" &
  done
  wait
}

# ---- Phase 2 short-form collections (Table 5 sample sizes) -----------------
collect_dataset popqa 2847
collect_dataset triviaqa 5000
collect_dataset nq_open 3610
collect_dataset truthfulqa 817
collect_dataset hotpotqa 7405
if [ -f "$DATA/freshqa.csv" ]; then collect_dataset freshqa 450 --path "$DATA/freshqa.csv"; fi

# ---- Anchors (disjoint from the PopQA test questions) ----------------------
CUDA_VISIBLE_DEVICES=0 trix anchors --config "$CFG" --n 2500 --exclude-runs "$RUNS"/popqa/* --out "$RUNS/anchors"
CAL="$RUNS/anchors/calibration.json"

# ---- Phase 1 pilot: 500 PopQA questions, llama as generator -----------------
CUDA_VISIBLE_DEVICES=0 trix collect --config "$CFG" --dataset popqa --limit 500 --generator llama \
  --baselines token_logprob,semantic_entropy,cross_model,metaqa --out "$RUNS/pilot_popqa"
trix evaluate --config "$CFG" --runs "$RUNS/pilot_popqa" --calibration "$CAL" --out "$RUNS/eval/pilot"

# ---- Phase 2 tables (per dataset, all generators pooled) --------------------
for ds in popqa triviaqa nq_open truthfulqa hotpotqa freshqa; do
  [ -d "$RUNS/$ds" ] || continue
  trix evaluate --config "$CFG" --runs "$RUNS"/$ds/* --calibration "$CAL" --out "$RUNS/eval/$ds"
done

# ---- Ablations E1-E5 (PopQA AUROC, TruthfulQA F1) ---------------------------
trix ablate --config "$CFG" --runs "$RUNS"/popqa/* --calibration "$CAL" --out "$RUNS/eval/ablations_popqa"
trix ablate --config "$CFG" --runs "$RUNS"/truthfulqa/* --calibration "$CAL" --out "$RUNS/eval/ablations_truthfulqa"

# ---- Closed-API generator (Table 12 last row) -------------------------------
if [ -n "${OPENAI_API_KEY:-}" ]; then
  CUDA_VISIBLE_DEVICES=0 trix collect --config configs/closed_generator.yaml --dataset popqa --limit 2847 \
    --out "$RUNS/popqa_gpt4"
  trix evaluate --config configs/closed_generator.yaml --runs "$RUNS/popqa_gpt4" --calibration "$CAL" \
    --out "$RUNS/eval/popqa_gpt4"
fi

# ---- Phase 3 long form and RAG ---------------------------------------------
if [ -f "$DATA/factscore/ChatGPT.jsonl" ]; then
  CUDA_VISIBLE_DEVICES=0 trix longform --config "$CFG" --kind factscore --path "$DATA/factscore/ChatGPT.jsonl" \
    --limit 500 --out "$RUNS/factscore"
fi
if [ -d "$DATA/ragtruth" ]; then
  CUDA_VISIBLE_DEVICES=1 trix longform --config "$CFG" --kind ragtruth --path "$DATA/ragtruth" --out "$RUNS/ragtruth"
fi
wait

# ---- Phase 4 risk control, taxonomy, mutation statistics --------------------
trix conformal --config "$CFG" --runs "$RUNS"/popqa/* --calibration "$CAL" --out "$RUNS/eval/conformal"
trix taxonomy  --config "$CFG" --runs "$RUNS"/popqa/* --calibration "$CAL" --out "$RUNS/eval/taxonomy"
trix mutations --runs "$RUNS"/popqa/* "$RUNS"/truthfulqa/* > "$RUNS/eval/mutation_stats.json"

# ---- A deployable detector --------------------------------------------------
trix fit --config "$CFG" --runs "$RUNS"/popqa/* --calibration "$CAL" --alpha 0.05 --out "$RUNS/detector"
echo "done: see $RUNS/eval"
