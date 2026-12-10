#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-$HOME/miniconda3/bin/python3.12}"
BASE="result/thesis_supplement/qwen3_14b_sf/wp2_aime"
mkdir -p "$BASE"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

run_rho_arm() {
  local arm="$1"
  local ratio="$2"
  local out="$BASE/${arm}.json"
  local log="$BASE/${arm}.log"
  if [[ -f "$out" ]] && grep -q "Final spatial masks:" "$log" 2>/dev/null; then
    echo "[SKIP] $out already completed"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] WP2 AIME $arm (taylor_prune_ratio=$ratio)"
  LLM_MAX_CONCURRENT_REQUESTS="${AIME_CONCURRENCY:-10}" \
    "$PY" experiments/run_aime.py \
      --llm_name Qwen/Qwen3-14B \
      --mode FullConnected \
      --agent_names BenchmarkAgent \
      --agent_nums 5 \
      --num_rounds 1 \
      --optimized_spatial \
      --optimized_temporal \
      --tool_aware_loss \
      --prune_criterion taylor \
      --taylor_prune_ratio "$ratio" \
      --seed 42 \
      --train_dataset_path dataset/AIME/train.jsonl \
      --train_limit_questions 20 \
      --num_iterations 5 \
      --batch_size 4 \
      --eval_batch_size 12 \
      --lr 0.1 \
      --delta 0.1 \
      --limit_questions 60 \
      --result_file "$out" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] WP2 AIME $arm"
}

run_rho_arm "04_AIME_Taylor_Rho05_Seed42" "0.05"
run_rho_arm "05_AIME_Taylor_Rho20_Seed42" "0.20"
run_rho_arm "06_AIME_Taylor_Rho30_Seed42" "0.30"

echo "[ALL_WP2_RHO_SENSITIVITY_COMPLETE $(date -u +%H:%M:%S)]"
