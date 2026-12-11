#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-$HOME/miniconda3/bin/python3.12}"
BASE="result/thesis_supplement/qwen25_14b_sf/wp3_joint_gpqa"
mkdir -p "$BASE"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

run_arm() {
  local arm="$1"; shift
  local out="$BASE/${arm}.json"
  local log="$BASE/${arm}.log"
  if [[ -f "$out" ]] && grep -q "GPQA Score:" "$log" 2>/dev/null; then
    echo "[SKIP] $out already completed"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] WP3 GPQA Qwen2.5 $arm"
  LLM_MAX_CONCURRENT_REQUESTS="${GPQA_CONCURRENCY:-10}"     "$PY" experiments/run_gpqa.py       --llm_name Qwen/Qwen2.5-14B-Instruct       --llm_enable_thinking false       --mode FullConnected       --agent_names BenchmarkAgent       --agent_nums 5       --num_rounds 1       --seed 42       --batch_size 4       --eval_batch_size 16       --result_file "$out"       "$@" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] WP3 GPQA Qwen2.5 $arm"
}

run_arm "01_GPQA_FullConnect_Tools_Qwen25" --seasc_enabled false
run_arm "02_GPQA_SEASC_FullConnect_Qwen25" --seasc_enabled true --eval_compress_messages true
run_arm "03_GPQA_Taylor_Qwen25" --optimized_spatial --optimized_temporal --tool_aware_loss --prune_criterion taylor --taylor_prune_ratio 0.10 --train_limit_questions 20 --num_iterations 5 --lr 0.1 --delta 0.1 --seasc_enabled false

TAYLOR_LOG="$BASE/03_GPQA_Taylor_Qwen25.log"
if [[ -f "$TAYLOR_LOG" ]] && grep -q "Final spatial masks:" "$TAYLOR_LOG"; then
  run_arm "04_GPQA_Joint_Taylor_SEASC_Qwen25" --load_frozen_masks "$TAYLOR_LOG" --seasc_enabled true --eval_compress_messages true
else
  echo "[WARN] Taylor frozen masks not found: $TAYLOR_LOG"
  exit 1
fi

echo "[ALL_WP3_GPQA_QWEN25_COMPLETE $(date -u +%H:%M:%S)]"
