#!/usr/bin/env bash
set -euo pipefail

# Local stage of the strict-625 transaction: `fieldforge eval` (FieldForge core
# eval_dng) with configs/eval/strict625.yaml, i.e. generate -> NequIP pre-relax
# -> relaxed CIFs under $REPORT_DIR/$RUN_NAME/relaxed_samples/. The engine passes
# every per-candidate value through the environment; unset optional values fall
# back to the config, which is the single source of protocol defaults.

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

CKPT="${CKPT:?set CKPT=path/to/checkpoint.pt}"
RUN_NAME="${RUN_NAME:?set RUN_NAME=tag}"
GPU="${GPU:-0}"
: "${DATA_ROOT:?set DATA_ROOT to the MP20 data directory}"
: "${NEQUIP_COMPILE_PATH:?set NEQUIP_COMPILE_PATH to the compiled NequIP model glob}"
: "${THERMO_PPD:?set THERMO_PPD to the MP2020 phase-diagram pickle}"
EVAL_CONFIG="${EVAL_CONFIG:-$ROOT/configs/eval/strict625.yaml}"
REPORT_DIR="${REPORT_DIR:-outputs/eval_rf/${RUN_NAME}}"
DRY_RUN="${DRY_RUN:-0}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
WARP_CACHE_BASE="${WARP_CACHE_BASE:-${TMPDIR:-/tmp}/${USER:-fieldforge}/warp_fieldforge}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$WARP_CACHE_BASE/${RUN_NAME}}"

truthy() {
  [[ "$1" == "1" || "$1" == "true" || "$1" == "yes" ]]
}

human_duration() {
  local total="$1"
  printf "%02d:%02d:%02d" "$((total / 3600))" "$(((total % 3600) / 60))" "$((total % 60))"
}

overrides=(
  --set "data_root=$DATA_ROOT"
  --set "nequip_compile_path=$NEQUIP_COMPILE_PATH"
  --set "thermo_ppd_mp=$THERMO_PPD"
  --set "report_dir=$REPORT_DIR"
  --set "run_name=$RUN_NAME"
)
optional_override() {
  [[ -n "$2" ]] && overrides+=(--set "$1=$2")
  return 0
}
optional_override sample_mode "${SAMPLE_MODE:-}"
optional_override num_samples "${NUM_SAMPLES:-}"
optional_override sample_seed "${SAMPLE_SEED:-}"
optional_override rf_num_steps "${RF_NUM_STEPS:-}"
optional_override thermo_count "${THERMO_COUNT:-}"
optional_override thermo_relax_steps "${RELAX_STEPS:-}"
optional_override rf_aa_coords "${RF_AA_COORDS:-}"
optional_override rf_aa_lattice "${RF_AA_LATTICE:-}"
optional_override rf_aa_t0 "${RF_AA_T0:-}"
optional_override rf_aa_power "${RF_AA_POWER:-}"
if [[ -n "${COMPUTE_WASSERSTEIN:-}" ]]; then
  if truthy "$COMPUTE_WASSERSTEIN"; then
    overrides+=(--set compute_wasserstein=true)
  else
    overrides+=(--set compute_wasserstein=false)
  fi
fi

cmd=(
  "$PYTHON_BIN" -m fieldforge.core._cli eval
  -c "$EVAL_CONFIG"
  --ckpt "$CKPT"
  "${overrides[@]}"
)

echo "[eval] run=$RUN_NAME ckpt=$CKPT gpu=$GPU config=$EVAL_CONFIG"
echo "[eval] evaluator: fieldforge eval (core eval_dng); relaxed CIFs -> $REPORT_DIR/$RUN_NAME/relaxed_samples"
if truthy "$DRY_RUN"; then
  printf '[dry-run] CUDA_VISIBLE_DEVICES=%q ' "$GPU"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$REPORT_DIR" "$WARP_CACHE_PATH"
start_ts="$(date +%s)"
set +e
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  "${cmd[@]}" 2>&1 | tee "$REPORT_DIR/${RUN_NAME}_eval.log"
status="${PIPESTATUS[0]}"
set -e
end_ts="$(date +%s)"
echo "[time] eval_end=$(date '+%F %T %Z') run=$RUN_NAME status=$status elapsed=$(human_duration "$((end_ts - start_ts))")"
exit "$status"
