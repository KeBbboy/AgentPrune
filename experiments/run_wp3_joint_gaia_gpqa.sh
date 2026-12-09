#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-$HOME/miniconda3/bin/python3.12}"
GAIA_BASE="result/thesis_supplement/qwen3_14b_sf/wp3_joint_gaia"
GPQA_BASE="result/thesis_supplement/qwen3_14b_sf/wp3_joint_gpqa"
GAIA_TAYLOR_LOG="Qwen3/Qwen3-14B/gaia/baseline/tool_aware_loss_taylor.log"
GPQA_TAYLOR_LOG="Qwen3/Qwen3-14B/gpqa/tool_aware_loss_taylor.log"
mkdir -p "$GAIA_BASE" "$GPQA_BASE"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

run_gaia_arm() {
  local arm="$1"; shift
  local out="$GAIA_BASE/${arm}.json"
  local log="$GAIA_BASE/${arm}.log"
  if [[ -f "$out" ]] && grep -q "GAIA Score:" "$log" 2>/dev/null; then
    echo "[SKIP] $out already completed"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] WP3 GAIA $arm"
  LLM_MAX_CONCURRENT_REQUESTS="${WP3_CONCURRENCY:-16}" \
    "$PY" experiments/run_gaia.py \
      --llm_name Qwen/Qwen3-14B \
      --mode FullConnected \
      --agent_names BenchmarkAgent \
      --agent_nums 5 \
      --num_rounds 1 \
      --seed 42 \
      --batch_size 4 \
      --eval_batch_size 16 \
      --result_file "$out" \
      "$@" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] WP3 GAIA $arm"
}

run_gpqa_arm() {
  local arm="$1"; shift
  local out="$GPQA_BASE/${arm}.json"
  local log="$GPQA_BASE/${arm}.log"
  if [[ -f "$out" ]] && grep -q "GPQA Score:" "$log" 2>/dev/null; then
    echo "[SKIP] $out already completed"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] WP3 GPQA $arm"
  LLM_MAX_CONCURRENT_REQUESTS="${WP3_CONCURRENCY:-16}" \
    "$PY" experiments/run_gpqa.py \
      --llm_name Qwen/Qwen3-14B \
      --mode FullConnected \
      --agent_names BenchmarkAgent \
      --agent_nums 5 \
      --num_rounds 1 \
      --seed 42 \
      --batch_size 4 \
      --eval_batch_size 16 \
      --result_file "$out" \
      "$@" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] WP3 GPQA $arm"
}

# 1. GAIA (165 questions): SEASC standalone & Joint (Taylor G* + SEASC)
run_gaia_arm "02_GAIA_SEASC_FullConnect" --seasc_enabled true --eval_compress_messages true
run_gaia_arm "04_GAIA_Joint_Taylor_SEASC" --load_frozen_masks "$GAIA_TAYLOR_LOG" --seasc_enabled true --eval_compress_messages true

# 2. GPQA (198 questions): SEASC standalone & Joint (Taylor G* + SEASC)
run_gpqa_arm "02_GPQA_SEASC_FullConnect" --seasc_enabled true --eval_compress_messages true
run_gpqa_arm "04_GPQA_Joint_Taylor_SEASC" --load_frozen_masks "$GPQA_TAYLOR_LOG" --seasc_enabled true --eval_compress_messages true

echo "[ALL_WP3_GAIA_GPQA_COMPLETE $(date -u +%H:%M:%S)]"
