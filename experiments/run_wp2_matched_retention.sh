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
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

run_arm() {
  local arm="$1"
  local crit="$2"
  local out="$BASE/${arm}.json"
  local log="$BASE/${arm}.log"
  if [[ -f "$out" ]]; then
    echo "[SKIP] $out already exists"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] AIME $arm (criterion=$crit)"
  LLM_MAX_CONCURRENT_REQUESTS="${AIME_CONCURRENCY:-10}"   "$PY" experiments/run_aime.py     --llm_name Qwen/Qwen3-14B     --mode FullConnected     --agent_names BenchmarkAgent     --agent_nums 5     --num_rounds 1     --optimized_spatial     --optimized_temporal     --tool_aware_loss     --prune_criterion "$crit"     --seed 42     --train_dataset_path dataset/AIME/train.jsonl     --train_limit_questions 20     --num_iterations 5     --batch_size 4     --lr 0.1     --delta 0.1     --limit_questions 60     --result_file "$out" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] AIME $arm"
}

run_arm "01_AIME_Taylor_Seed42" "taylor"
run_arm "02_AIME_Magnitude_Seed42" "magnitude"
run_arm "03_AIME_Random_Seed42" "random"

echo "[ALL_WP2_COMPLETE $(date -u +%H:%M:%S)]"
