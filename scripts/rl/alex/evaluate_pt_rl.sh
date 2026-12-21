#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$ROOT"

: "${CKPT:?set CKPT to the historical PT-to-RL representative checkpoint}"
GPU_LIST="${GPU_LIST:-0}"
RUN_NAME="${RUN_NAME:-alex_pt_to_rl_strict625}"
PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT/artifacts/$RUN_NAME}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python3)"

PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_BIN" scripts/rl/evaluation/strict625.py \
  --candidate "alex_pt_to_rl=$CKPT" \
  --gpus "$GPU_LIST" \
  --pipeline-root "$PIPELINE_ROOT" \
  --sample-seed 21793 \
  --aa-coords "${AA_COORDS:-4}" \
  --aa-lattice 0 \
  --rf-steps 150 \
  --min-mace-coverage "${MIN_MACE_COVERAGE:-0.8}" \
  --max-attempts "${MAX_ATTEMPTS:-3}" \
  --no-continue-on-error \
  --completion-marker "$PIPELINE_ROOT/STRICT_COMPLETE.json" \
  "$@"
