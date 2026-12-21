#!/usr/bin/env bash
set -euo pipefail

CIF_DIR="${CIF_DIR:?set CIF_DIR=path/to/cifs}"
if [[ "$CIF_DIR" != /* ]]; then
  CIF_DIR="$(pwd)/$CIF_DIR"
fi
BENCH_NAME="${BENCH_NAME:?set BENCH_NAME=result_name}"
GPU="${GPU:-0}"
: "${LEM_ROOT:?set LEM_ROOT to the LeMat-GenBench checkout}"
: "${CACHE_ROOT:?set CACHE_ROOT to a writable cache directory}"
LEM_PYTHON="${LEM_PYTHON:-$LEM_ROOT/.venv-lemat-shared/bin/python}"
CONFIG="${CONFIG:-comprehensive_multi_mlip_hull_prerelaxed_cuda}"
BENCH_FAMILIES="${BENCH_FAMILIES:-sun stability}"
LEM_LOG_DIR="${LEM_LOG_DIR:-$LEM_ROOT/run_logs}"
DRY_RUN="${DRY_RUN:-0}"
WARP_CACHE_PATH="${WARP_CACHE_PATH:-$CACHE_ROOT/warp_fieldforge_gpu${GPU}}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT}"
HF_HOME="${HF_HOME:-$CACHE_ROOT/huggingface}"
TORCH_HOME="${TORCH_HOME:-$CACHE_ROOT/torch}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "$LEM_LOG_DIR" "$WARP_CACHE_PATH"
export WARP_CACHE_PATH XDG_CACHE_HOME HF_HOME TORCH_HOME
export HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
if [[ "$CONFIG" == *mace* ]]; then
  MACE_MODEL_CACHE="${MACE_MODEL_CACHE:-$CACHE_ROOT/mace/macempa0mediummodel}"
  MACE_HULL_LOCAL="${MACE_HULL_LOCAL:-$LEM_ROOT/data/convex_hulls/mace_mp_above_hull_dataset.parquet}"
  MACE_HULL_MATRIX_LOCAL="${MACE_HULL_MATRIX_LOCAL:-$LEM_ROOT/data/convex_hulls/mace_mp_above_hull_composition_matrix.npz}"
  [[ -s "$MACE_MODEL_CACHE" ]] || {
    echo "[error] missing offline MACE model cache: $MACE_MODEL_CACHE" >&2
    exit 2
  }
  [[ -s "$MACE_HULL_LOCAL" ]] || {
    echo "[error] missing offline MACE hull parquet: $MACE_HULL_LOCAL" >&2
    exit 2
  }
  [[ -s "$MACE_HULL_MATRIX_LOCAL" ]] || {
    echo "[error] missing offline MACE hull composition matrix: $MACE_HULL_MATRIX_LOCAL" >&2
    exit 2
  }
fi
cmd=(
  "$LEM_PYTHON" scripts/run_benchmarks.py
  --cifs "$CIF_DIR"
  --config "$CONFIG"
  --name "$BENCH_NAME"
  --fingerprint-method structure-matcher
)
if [[ -n "$BENCH_FAMILIES" ]]; then
  read -r -a families <<< "${BENCH_FAMILIES//,/ }"
  cmd+=(--families "${families[@]}")
fi

if [[ "$DRY_RUN" == "1" || "$DRY_RUN" == "true" ]]; then
  printf '[dry-run] XDG_CACHE_HOME=%q HF_HOME=%q cd %q && CUDA_VISIBLE_DEVICES=%q ' \
    "$XDG_CACHE_HOME" "$HF_HOME" "$LEM_ROOT" "$GPU"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

cd "$LEM_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" "${cmd[@]}" 2>&1 | tee "$LEM_LOG_DIR/${BENCH_NAME}.log"
