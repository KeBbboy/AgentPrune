#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-$HOME/miniconda3/bin/python3.12}"
BASE="result/thesis_supplement/qwen3_14b_sf/wp2_gaia"
mkdir -p "$BASE"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

OUT="$BASE/01_GAIA_Taylor_Rho20_Seed42.json"
LOG="$BASE/01_GAIA_Taylor_Rho20_Seed42.log"

if [[ -f "$OUT" ]] && grep -q "GAIA Score:" "$LOG" 2>/dev/null; then
  echo "[SKIP] $OUT already completed"
  exit 0
fi

echo "[START $(date -u +%H:%M:%S)] WP2 GAIA rho=0.20"
LLM_MAX_CONCURRENT_REQUESTS="${GAIA_CONCURRENCY:-10}"   "$PY" experiments/run_gaia.py     --llm_name Qwen/Qwen3-14B     --mode FullConnected     --agent_names BenchmarkAgent     --agent_nums 5     --num_rounds 1     --optimized_spatial     --optimized_temporal     --tool_aware_loss     --prune_criterion taylor     --taylor_prune_ratio 0.20     --seed 42     --train_limit_questions 20     --num_iterations 5     --batch_size 4     --eval_batch_size 16     --lr 0.1     --delta 0.1     --result_file "$OUT" > "$LOG" 2>&1
echo "[DONE  $(date -u +%H:%M:%S)] WP2 GAIA rho=0.20"
