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

OUT="$BASE/05_AIME_Joint_IndegreeComp.json"
LOG="$BASE/05_AIME_Joint_IndegreeComp.log"

if [[ -f "$OUT" ]] && grep -q "SampleAgentLLMUsage:" "$LOG" 2>/dev/null; then
  echo "[SKIP] $OUT already exists"
  exit 0
fi

echo "[START $(date -u +%H:%M:%S)] WP3 05_AIME_Joint_IndegreeComp"
LLM_MAX_CONCURRENT_REQUESTS="${WP3_CONCURRENCY:-12}" \
  "$PY" experiments/run_aime.py \
    --llm_name Qwen/Qwen3-14B \
    --mode FullConnected \
    --agent_names BenchmarkAgent \
    --agent_nums 5 \
    --num_rounds 1 \
    --seed 42 \
    --batch_size 4 \
    --eval_batch_size 15 \
    --limit_questions 60 \
    --result_file "$OUT" \
    --load_frozen_masks "$WP2_TAYLOR_LOG" \
    --seasc_enabled true \
    --eval_compress_messages true \
    --seasc_indegree_compensate true \
    --seasc_low_indegree_rho_min 0.70 \
    --seasc_min_peers_for_entropy 3 > "$LOG" 2>&1
echo "[DONE  $(date -u +%H:%M:%S)] WP3 05_AIME_Joint_IndegreeComp"
echo "[ALL_WP3_COMPS_COMPLETE $(date -u +%H:%M:%S)]"
