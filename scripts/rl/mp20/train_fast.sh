#!/usr/bin/env bash
# Single-seed training only. Keep historical checkpoint and campaign checks separate.
set -euo pipefail
: "${BASE_CHECKPOINT:?set BASE_CHECKPOINT to an SFT checkpoint with EMA weights}"
: "${DATA_ROOT:?set DATA_ROOT to the full MP-20 directory}"
: "${NEQUIP_COMPILE_PATH:?set NEQUIP_COMPILE_PATH to the compiled batch model}"
: "${THERMO_PPD:?set THERMO_PPD to the phase diagram}"
: "${OUTPUT_DIR:?set OUTPUT_DIR to a new run directory}"
TRAIN_SEED="${TRAIN_SEED:-42}"
CONTROL="$(cd "$(dirname "$0")" && pwd)"
source "$CONTROL/o06_args.sh"
options=(--reuse_policy_forward)
case "${RL_MODE:-fast}" in
  fast) options+=(--compile_blocks --fused_adamw) ;;
  conservative) ;;
  *) echo "RL_MODE must be fast or conservative" >&2; exit 2 ;;
esac
if [[ -n "${RESUME:-}" ]]; then
  options+=(--resume "$RESUME")
elif [[ -e "$OUTPUT_DIR/run_config.json" || -e "$OUTPUT_DIR/diagnostics.jsonl" ]]; then
  echo "Use a fresh OUTPUT_DIR or set RESUME to a training state" >&2
  exit 2
fi
export PYTHONPATH="$CONTROL/../../../src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON_BIN:-python3}" -m fieldforge.rl.train_rf_grpo \
  --output_dir "$OUTPUT_DIR" --max_iters "${MAX_ITERS:-40}" \
  "${o06_args[@]}" "${options[@]}"
