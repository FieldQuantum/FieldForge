#!/usr/bin/env bash
set -euo pipefail

CONTROL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$CONTROL/../../.." && pwd)"
cd "$ROOT"

if [[ "${ALLOW_DIRTY_SOURCE:-0}" != 1 ]] && [[ -n "$(git status --porcelain)" ]]; then
  echo "[error] source checkout is dirty; commit/stash changes or set ALLOW_DIRTY_SOURCE=1 for development only" >&2
  exit 2
fi

: "${BASE_CHECKPOINT:?set BASE_CHECKPOINT to the DNG-FF-25k SFT checkpoint}"
: "${DATA_ROOT:?set DATA_ROOT to the MP20 data directory}"
: "${NEQUIP_COMPILE_PATH:?set NEQUIP_COMPILE_PATH to the compiled NequIP model glob}"
: "${THERMO_PPD:?set THERMO_PPD to the MP2020 phase-diagram pickle}"
: "${LEM_ROOT:?set LEM_ROOT to the LeMat-GenBench checkout}"
: "${MACE_MODEL_CACHE:?set MACE_MODEL_CACHE to the offline MACE model file}"

GPU="${GPU:-0}"
BASELINE_TAG="${BASELINE_TAG:-sft_backbone_aa04}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "[error] invalid GPU=$GPU" >&2; exit 2; }
[[ "$BASELINE_TAG" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "[error] unsafe BASELINE_TAG=$BASELINE_TAG" >&2
  exit 2
}

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_BIN="$(command -v "$PYTHON_BIN" || true)"
[[ -n "$PYTHON_BIN" ]] || { echo "[error] PYTHON_BIN is not executable" >&2; exit 3; }
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$ROOT/artifacts}"
CACHE_ROOT="${CACHE_ROOT:-$ARTIFACT_ROOT/cache}"
LEM_PYTHON="${LEM_PYTHON:-$LEM_ROOT/.venv-lemat-shared/bin/python}"
MACE_HULL_LOCAL="${MACE_HULL_LOCAL:-$LEM_ROOT/data/convex_hulls/mace_mp_above_hull_dataset.parquet}"
MACE_HULL_MATRIX_LOCAL="${MACE_HULL_MATRIX_LOCAL:-$LEM_ROOT/data/convex_hulls/mace_mp_above_hull_composition_matrix.npz}"
EXPECTED_BASE_SHA="aa1d7695e18bdaa61ddbd5b0cc1d98e7b4835c5d486755d7169c4555c43d1fed"
BASELINE_ROOT="$ARTIFACT_ROOT/baselines/$BASELINE_TAG"
SUMMARY="$CONTROL/summarize_baseline.py"

for path in "$BASE_CHECKPOINT" "$THERMO_PPD" "$MACE_MODEL_CACHE" \
  "$MACE_HULL_LOCAL" "$MACE_HULL_MATRIX_LOCAL" "$ROOT/scripts/rl/evaluation/strict625.py" \
  "$SUMMARY"; do
  [[ -s "$path" ]] || { echo "[error] missing dependency=$path" >&2; exit 3; }
done
[[ -d "$DATA_ROOT" ]] || { echo "[error] missing DATA_ROOT=$DATA_ROOT" >&2; exit 3; }
[[ -d "$LEM_ROOT" && -x "$LEM_PYTHON" ]] || {
  echo "[error] invalid LeMat-GenBench environment: root=$LEM_ROOT python=$LEM_PYTHON" >&2
  exit 3
}
compgen -G "$NEQUIP_COMPILE_PATH" >/dev/null || {
  echo "[error] NEQUIP_COMPILE_PATH matched no files: $NEQUIP_COMPILE_PATH" >&2
  exit 3
}
actual_base_sha="$(sha256sum "$BASE_CHECKPOINT" | awk '{print $1}')"
[[ "$actual_base_sha" == "$EXPECTED_BASE_SHA" ]] || {
  echo "[error] base checkpoint SHA mismatch: expected=$EXPECTED_BASE_SHA actual=$actual_base_sha" >&2
  exit 3
}

mkdir -p "$CACHE_ROOT"
export PYTHON_BIN DATA_ROOT NEQUIP_COMPILE_PATH THERMO_PPD LEM_ROOT LEM_PYTHON CACHE_ROOT
export MACE_MODEL_CACHE MACE_HULL_LOCAL MACE_HULL_MATRIX_LOCAL

for aa in 0 4; do
  pipeline="$BASELINE_ROOT/aa${aa}"
  marker="$pipeline/STRICT_COMPLETE.json"
  args=(
    --candidate "SFT_BASE_AA${aa}=$BASE_CHECKPOINT"
    --gpus "$GPU"
    --pipeline-root "$pipeline"
    --sample-seed 21793
    --aa-coords "$aa"
    --aa-lattice 0
    --rf-steps 150
    --min-mace-coverage 0.8
    --max-attempts 3
    --no-continue-on-error
    --completion-marker "$marker"
  )
  if [[ "${PREPARE_ONLY:-0}" == 1 || "${DRY_RUN:-0}" == 1 ]]; then
    args+=(--dry-run)
  fi

  SAMPLE_MODE=ema XDG_CACHE_HOME="$CACHE_ROOT" HF_HOME="$CACHE_ROOT/huggingface" \
    TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    "$PYTHON_BIN" "$ROOT/scripts/rl/evaluation/strict625.py" "${args[@]}"
done

if [[ "${PREPARE_ONLY:-0}" == 1 || "${DRY_RUN:-0}" == 1 ]]; then
  echo "[prepare-only] backbone AA0 and AA4 commands validated; no evaluation started"
  exit 0
fi

"$PYTHON_BIN" "$SUMMARY" \
  --baseline-root "$BASELINE_ROOT" \
  --checkpoint "$BASE_CHECKPOINT" \
  --expected-sha256 "$EXPECTED_BASE_SHA"
[[ -s "$BASELINE_ROOT/BASELINE_COMPLETE" ]] || {
  echo "[error] matched AA0/AA4 baseline summary is incomplete" >&2
  exit 4
}
echo "[baseline-complete] result=$BASELINE_ROOT/results.md"
