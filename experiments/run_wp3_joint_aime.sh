#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-$HOME/miniconda3/bin/python3.12}"
BASE="result/thesis_supplement/qwen3_14b_sf/wp3_joint_aime"
WP2_TAYLOR_LOG="result/thesis_supplement/qwen3_14b_sf/wp2_aime/01_AIME_Taylor_Seed42.log"
mkdir -p "$BASE"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

run_eval_arm() {
  local arm="$1"; shift
  local out="$BASE/${arm}.json"
  local log="$BASE/${arm}.log"
  if [[ -f "$out" ]]; then
    echo "[SKIP] $out already exists"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] WP3 $arm"
  LLM_MAX_CONCURRENT_REQUESTS="${WP3_CONCURRENCY:-12}"   "$PY" experiments/run_aime.py     --llm_name Qwen/Qwen3-14B     --mode FullConnected     --agent_names BenchmarkAgent     --agent_nums 5     --num_rounds 1     --seed 42     --batch_size 4     --eval_batch_size 12     --limit_questions 60     --result_file "$out"     "$@" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] WP3 $arm"
}

# Cell (0,0): FullConnect+Tools (no pruning, no SEASC)
run_eval_arm "01_AIME_FullConnect_Tools" --seasc_enabled false

# Cell (1,0): Ch3-SEASC on FullConnect+Tools (no pruning, SEASC enabled)
run_eval_arm "02_AIME_SEASC_FullConnect" --seasc_enabled true --eval_compress_messages true

# Cell (1,1): Ch5-Joint (Taylor frozen sparse graph G* + SEASC enabled)
if [[ -f "$WP2_TAYLOR_LOG" ]] && grep -q "Final spatial masks:" "$WP2_TAYLOR_LOG"; then
  run_eval_arm "04_AIME_Joint_Taylor_SEASC" --load_frozen_masks "$WP2_TAYLOR_LOG" --seasc_enabled true --eval_compress_messages true
else
  echo "[WARN] WP2 Taylor log frozen masks not ready yet: $WP2_TAYLOR_LOG"
  exit 1
fi

echo "[ALL_WP3_COMPLETE $(date -u +%H:%M:%S)]"
