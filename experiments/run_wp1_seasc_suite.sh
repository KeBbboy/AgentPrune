#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-$HOME/miniconda3/bin/python3.12}"
BASE="result/thesis_supplement/qwen3_14b_sf/wp1_seasc"
mkdir -p "$BASE/mmlu" "$BASE/aqua"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LLM_RETRY_ATTEMPTS="${LLM_RETRY_ATTEMPTS:-12}"

run_mmlu() {
  local arm="$1"; shift
  local out="$BASE/mmlu/${arm}.json"
  local log="$BASE/mmlu/${arm}.log"
  if [[ -f "$out" ]]; then
    echo "[SKIP] $out already exists"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] MMLU $arm"
  LLM_MAX_CONCURRENT_REQUESTS="${MMLU_CONCURRENCY:-14}" \
  "$PY" experiments/run_seasc_mmlu.py \
    --arm_name "$arm" \
    --model Qwen/Qwen3-14B \
    --limit_questions 153 \
    --batch_size 14 \
    --out_json "$out" \
    "$@" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] MMLU $arm"
}

run_aqua() {
  local arm="$1"; shift
  local out="$BASE/aqua/${arm}.json"
  local log="$BASE/aqua/${arm}.log"
  if [[ -f "$out" ]]; then
    echo "[SKIP] $out already exists"
    return 0
  fi
  echo "[START $(date -u +%H:%M:%S)] AQuA $arm"
  LLM_MAX_CONCURRENT_REQUESTS="${AQUA_CONCURRENCY:-10}" \
  "$PY" experiments/run_seasc_aqua.py \
    --arm_name "$arm" \
    --model Qwen/Qwen3-14B \
    --limit_questions 254 \
    --batch_size 10 \
    --out_json "$out" \
    "$@" > "$log" 2>&1
  echo "[DONE  $(date -u +%H:%M:%S)] AQuA $arm"
}

# Work Point 1 (Chapter 3): SEASC Core Ablation on MMLU (R=1, apples-to-apples with main table)
run_mmlu 01_SEASC_Full_R1        --num_rounds 1 --alpha 0.5 --use_entropy true  --use_role true  --use_temporal true  --record_traces true
run_mmlu 02_SEASC_wo_Entropy_R1  --num_rounds 1 --alpha 0.5 --use_entropy false --use_role true  --use_temporal true  --fixed_rho 0.45
run_mmlu 03_SEASC_wo_Role_R1     --num_rounds 1 --alpha 0.5 --use_entropy true  --use_role false --use_temporal true
run_mmlu 04_SEASC_alpha0_R1      --num_rounds 1 --alpha 0.0 --use_entropy true  --use_role true  --use_temporal true

# Work Point 1 (Chapter 3): SEASC Coupling Verification on AQuA (R=1, 254-Q)
run_aqua 01_AQuA_SEASC_Full_R1   --num_rounds 1 --alpha 0.5 --use_entropy true  --use_role true  --use_temporal true  --record_traces true

# Work Point 1 (Chapter 3): Multi-Round Temporal Belief-State Summary Ablation on MMLU (R=2)
run_mmlu 05_SEASC_Full_R2        --num_rounds 2 --alpha 0.5 --use_entropy true  --use_role true  --use_temporal true  --record_traces true
run_mmlu 06_SEASC_wo_Temporal_R2 --num_rounds 2 --alpha 0.5 --use_entropy true  --use_role true  --use_temporal false

echo "[ALL_WP1_COMPLETE $(date -u +%H:%M:%S)]"
