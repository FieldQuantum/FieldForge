#!/usr/bin/env bash
set -euo pipefail

CONTROL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$CONTROL/../../.." && pwd)"
cd "$ROOT"

if [[ "${ALLOW_DIRTY_SOURCE:-0}" != 1 ]] && [[ -n "$(git status --porcelain)" ]]; then
  echo "[error] source checkout is dirty; commit/stash changes or set ALLOW_DIRTY_SOURCE=1 for development only" >&2
  exit 2
fi

: "${BATCH_TAG:?set a unique, reusable BATCH_TAG (example: collaborator1_o06_aa4_r1)}"
[[ "$BATCH_TAG" =~ ^[A-Za-z0-9._-]+$ ]] || {
  echo "[error] unsafe BATCH_TAG=$BATCH_TAG" >&2
  exit 2
}

GPU_LIST_STR="${GPU_LIST:-0,1,2,3}"
: "${BASE_CHECKPOINT:?set BASE_CHECKPOINT to the DNG-FF-25k SFT checkpoint}"
: "${DATA_ROOT:?set DATA_ROOT to the MP20 data directory}"
: "${NEQUIP_COMPILE_PATH:?set NEQUIP_COMPILE_PATH to the compiled NequIP model glob}"
: "${THERMO_PPD:?set THERMO_PPD to the MP2020 phase-diagram pickle}"
: "${LEM_ROOT:?set LEM_ROOT to the LeMat-GenBench checkout}"
: "${MACE_MODEL_CACHE:?set MACE_MODEL_CACHE to the offline MACE model file}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHON_BIN="$(command -v "$PYTHON_BIN" || true)"
[[ -n "$PYTHON_BIN" ]] || { echo "[error] PYTHON_BIN is not executable" >&2; exit 3; }
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$ROOT/artifacts}"
CACHE_ROOT="${CACHE_ROOT:-$ARTIFACT_ROOT/cache}"
LEM_PYTHON="${LEM_PYTHON:-$LEM_ROOT/.venv-lemat-shared/bin/python}"
MACE_HULL_LOCAL="${MACE_HULL_LOCAL:-$LEM_ROOT/data/convex_hulls/mace_mp_above_hull_dataset.parquet}"
MACE_HULL_MATRIX_LOCAL="${MACE_HULL_MATRIX_LOCAL:-$LEM_ROOT/data/convex_hulls/mace_mp_above_hull_composition_matrix.npz}"
EXPECTED_BASE_SHA="aa1d7695e18bdaa61ddbd5b0cc1d98e7b4835c5d486755d7169c4555c43d1fed"
TAG="$BATCH_TAG"
CONFIG="$ROOT/configs/rl/paper/mp20_pt_sft_rl.yaml"
METHOD_CONFIG="$ROOT/configs/rl/methods/stability_rl.json"
REFERENCE_RESULT="$ROOT/reproducibility/rl/results/mp20/stability_rl_aa4_strict625.json"
CAMPAIGN_ROOT="$ARTIFACT_ROOT/mp20_o06_paper_reproduction_${TAG}"
export PYTHON_BIN DATA_ROOT NEQUIP_COMPILE_PATH THERMO_PPD LEM_ROOT LEM_PYTHON CACHE_ROOT
export MACE_MODEL_CACHE MACE_HULL_LOCAL MACE_HULL_MATRIX_LOCAL

read -r -a GPUS <<< "${GPU_LIST_STR//,/ }"
[[ "${#GPUS[@]}" -eq 4 ]] || { echo "[error] exactly four GPUs required" >&2; exit 2; }
[[ "$(printf '%s\n' "${GPUS[@]}" | sort -u | wc -l | tr -d ' ')" -eq 4 ]] || {
  echo "[error] duplicate GPU ids" >&2
  exit 2
}
visible_count="$(nvidia-smi -L | wc -l | tr -d ' ')"
for gpu in "${GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && "$gpu" -lt "$visible_count" ]] || {
    echo "[error] invalid GPU=$gpu" >&2
    exit 2
  }
  total_mib="$(nvidia-smi --id="$gpu" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')"
  (( total_mib >= 80000 )) || {
    echo "[error] GPU=$gpu has only ${total_mib} MiB; A100-80GB class required" >&2
    exit 3
  }
done

for path in "$PYTHON_BIN" "$BASE_CHECKPOINT" "$MACE_MODEL_CACHE" \
  "$MACE_HULL_LOCAL" "$MACE_HULL_MATRIX_LOCAL" "$CONFIG" \
  "$CONTROL/run_seed.sh" "$CONTROL/o06_args.sh" "$CONTROL/select_strict625.py" \
  "$CONTROL/aggregate.py" "$METHOD_CONFIG" "$REFERENCE_RESULT" \
  "$ROOT/src/fieldforge/rl/train_rf_grpo.py" \
  "$ROOT/scripts/rl/evaluation/strict625.py" \
  "$ROOT/configs/eval/strict625.yaml" \
  "$ROOT/scripts/rl/campaign/run.py"; do
  [[ -s "$path" ]] || { echo "[error] missing dependency=$path" >&2; exit 3; }
done
[[ -d "$DATA_ROOT" ]] || { echo "[error] missing DATA_ROOT=$DATA_ROOT" >&2; exit 3; }
[[ -s "$THERMO_PPD" ]] || { echo "[error] missing THERMO_PPD=$THERMO_PPD" >&2; exit 3; }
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

mkdir -p "$ARTIFACT_ROOT" "$CACHE_ROOT"
available_kib="$(df -Pk "$ARTIFACT_ROOT" | awk 'NR==2 {print $4}')"
available_inodes="$(df -Pi "$ARTIFACT_ROOT" | awk 'NR==2 {print $4}')"
min_free_kib="${MIN_FREE_KIB:-209715200}"
min_free_inodes="${MIN_FREE_INODES:-1000000}"
(( available_kib >= min_free_kib )) || {
  echo "[error] insufficient disk: free_kib=$available_kib required_kib=$min_free_kib" >&2
  exit 3
}
(( available_inodes >= min_free_inodes )) || {
  echo "[error] insufficient inodes: free=$available_inodes required=$min_free_inodes" >&2
  exit 3
}

mkdir -p "$CAMPAIGN_ROOT"
exec 8>"$CAMPAIGN_ROOT/.launcher.lock"
flock -n 8 || { echo "[error] launcher already active=$CAMPAIGN_ROOT" >&2; exit 4; }
exec > >(tee -a "$CAMPAIGN_ROOT/launcher.log") 2>&1
echo "[launcher-start] utc=$(date -u +%FT%TZ) host=$(hostname) tag=$TAG recipe=O06 gpus=${GPUS[*]}"

unique_suffix() {
  printf '%s.%s.%s.%s\n' "$(hostname)" "$BASHPID" "$RANDOM" "$(date -u +%s%N)"
}

SNAPSHOT="$CAMPAIGN_ROOT/source_snapshot_v1"
if [[ -s "$SNAPSHOT/SNAPSHOT_COMPLETE" ]]; then
  (cd "$SNAPSHOT" && sha256sum -c SOURCE_SHA256SUMS >/dev/null) || {
    echo "[error] frozen snapshot SHA failure" >&2
    exit 4
  }
else
  snapshot_tmp="$CAMPAIGN_ROOT/.source_snapshot_v1.tmp.$(unique_suffix)"
  mkdir -p "$snapshot_tmp/scripts/rl" "$snapshot_tmp/control" "$snapshot_tmp/configs/eval" \
    "$snapshot_tmp/checkpoints/backbones/dng_FF_sft-qb-onhull00"
  cp -a "$ROOT/src" "$snapshot_tmp/src"
  cp -a "$ROOT/scripts/rl/evaluation" "$snapshot_tmp/scripts/rl/evaluation"
  cp -a "$ROOT/scripts/rl/campaign" "$snapshot_tmp/scripts/rl/campaign"
  cp "$ROOT/configs/eval/strict625.yaml" "$snapshot_tmp/configs/eval/strict625.yaml"
  cp "$CONTROL/run_seed.sh" "$CONTROL/o06_args.sh" "$snapshot_tmp/control/"
  cp "$CONTROL/select_strict625.py" "$snapshot_tmp/control/select_strict625.py"
  cp "$CONTROL/aggregate.py" "$snapshot_tmp/control/aggregate.py"
  cp "$CONFIG" "$snapshot_tmp/control/campaign.yaml"
  cp "$METHOD_CONFIG" "$snapshot_tmp/control/o06.json"
  cp "$REFERENCE_RESULT" "$snapshot_tmp/control/expected_results.json"
  cp "$CONTROL/README.md" "$snapshot_tmp/control/README.md"
  cp "$0" "$snapshot_tmp/control/run_reproduction.sh"
  "$PYTHON_BIN" - "$snapshot_tmp/control/campaign.yaml" "$ARTIFACT_ROOT" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
artifact_root = sys.argv[2]
lines = path.read_text(encoding="utf-8").splitlines()
matches = [index for index, line in enumerate(lines) if line.startswith("artifact_root:")]
assert len(matches) == 1
lines[matches[0]] = f"artifact_root: {artifact_root}"
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
  ln -s "$BASE_CHECKPOINT" "$snapshot_tmp/checkpoints/backbones/dng_FF_sft-qb-onhull00/step_0025000.pt"
  find "$snapshot_tmp" -type f -name '*.py[co]' -delete
  find "$snapshot_tmp" -depth -type d -name __pycache__ -empty -delete
  git -c safe.directory="$ROOT" rev-parse HEAD > "$snapshot_tmp/GIT_HEAD"
  git -c safe.directory="$ROOT" status --short > "$snapshot_tmp/GIT_STATUS"
  (cd "$snapshot_tmp" && find src scripts configs control -type f -print0 | \
    sort -z | xargs -0 sha256sum > SOURCE_SHA256SUMS)
  printf 'created_utc=%s\nsource_root=%s\nprotocol=MP20_O06_EMA_4seed_AA4_strict625_v1\n' \
    "$(date -u +%FT%TZ)" "$ROOT" > "$snapshot_tmp/SNAPSHOT_COMPLETE"
  mv "$snapshot_tmp" "$SNAPSHOT"
fi

protocol_tmp="$(mktemp "$CAMPAIGN_ROOT/.protocol.expected.XXXXXX")"
engine_preflight_root=""
cleanup() {
  rm -f "$protocol_tmp"
  if [[ "$engine_preflight_root" == /tmp/fieldforge-o06-eval-preflight.* ]]; then
    rm -rf "$engine_preflight_root"
  fi
}
trap cleanup EXIT
printf '%s\n' \
  "batch_tag=$BATCH_TAG" \
  "recipe=O06" \
  "training_route=SFT_EMA_to_single_stage_O06_RL" \
  "base_checkpoint_sha256=$EXPECTED_BASE_SHA" \
  "initialization=EMA" \
  "checkpoint_evaluation_mode=regular" \
  "training_seeds=42,101,157,211" \
  "training=inner1_iter40_checkpoints10,20,30,40" \
  "optimizer=lr8e-5_eta0.15/0.15/0.15_kl5e-4_grad25stratified_clip0.03_gradclip2_ref5" \
  "reward=stability1_metastable2_stable1_compvalid1_creativity1.5_compdiv1_structdiv0.25" \
  "evaluation=AA4_selection_plus_matched_AA0_AAlattice0_strict625_seed21793_RF150_relax200" \
  "selection=per_seed_Combined_MSUN_Valid_earlier" \
  "method_config_sha256=$(sha256sum "$METHOD_CONFIG" | awk '{print $1}')" \
  "checkpoint_loader_compat=missing_objective_with_rf_num_steps_implies_rflow;missing_sample_num_steps_uses_rf_num_steps" \
  "snapshot_manifest_sha256=$(sha256sum "$SNAPSHOT/SOURCE_SHA256SUMS" | awk '{print $1}')" > "$protocol_tmp"
if [[ -s "$CAMPAIGN_ROOT/protocol.env" ]]; then
  cmp -s "$protocol_tmp" "$CAMPAIGN_ROOT/protocol.env" || {
    echo "[error] protocol mismatch; use a new BATCH_TAG" >&2
    exit 4
  }
else
  mv "$protocol_tmp" "$CAMPAIGN_ROOT/protocol.env"
fi

PYTHONPATH="$SNAPSHOT/src" "$PYTHON_BIN" - "$BASE_CHECKPOINT" <<'PY'
import sys
from fieldforge.rl.grpo.checkpoint_loader import load_checkpoint, normalize_model_args_compat

ckpt = load_checkpoint(sys.argv[1])
resolved = normalize_model_args_compat(ckpt["model_args"])
assert "ema_state_dict" in ckpt
assert resolved["objective"] == "rflow"
assert int(resolved["rf_num_steps"]) == 150
assert int(resolved["sample_num_steps"]) == 150
print("[preflight] SFT EMA exists; objective=rflow sample_num_steps=150")
PY

engine_preflight_root="$(mktemp -d "/tmp/fieldforge-o06-eval-preflight.XXXXXX")"
for preflight_aa in 0 4; do
  PROJECT_ROOT="$SNAPSHOT" PIPELINE_ROOT="$engine_preflight_root/aa${preflight_aa}" DRY_RUN=1 \
    GPU_LIST="${GPUS[0]}" SAMPLE_MODE=ema SAMPLE_SEED=21793 RF_AA_COORDS="$preflight_aa" \
    RF_AA_LATTICE=0 RF_NUM_STEPS=150 \
    bash "$SNAPSHOT/scripts/rl/evaluation/engine/bash/run_single_seed625_mace_batch.sh" \
      "O06_PREFLIGHT_AA${preflight_aa}=$BASE_CHECKPOINT"
done
rm -rf "$engine_preflight_root"
engine_preflight_root=""

echo "[preflight] snapshot=$SNAPSHOT free_gib=$((available_kib/1024/1024)) free_inodes=$available_inodes"
"$PYTHON_BIN" "$SNAPSHOT/scripts/rl/campaign/run.py" \
  --config "$SNAPSHOT/control/campaign.yaml" --tag "$TAG" --gpus "$GPU_LIST_STR" --dry-run
seeds=(42 101 157 211)
for index in "${!GPUS[@]}"; do
  env TRAIN_SEED="${seeds[$index]}" TAG="$TAG" CAMPAIGN_ROOT="$CAMPAIGN_ROOT" \
    SNAPSHOT="$SNAPSHOT" GPU="${GPUS[$index]}" DRY_RUN=1 \
    bash "$SNAPSHOT/control/run_seed.sh"
done
echo "[preflight] all four O06 branches passed"
if [[ "${PREPARE_ONLY:-0}" == 1 || "${DRY_RUN:-0}" == 1 ]]; then
  echo "[prepare-only] no training/evaluation started"
  exit 0
fi

runner_status=0
"$PYTHON_BIN" "$SNAPSHOT/scripts/rl/campaign/run.py" \
  --config "$SNAPSHOT/control/campaign.yaml" --tag "$TAG" --gpus "$GPU_LIST_STR" || runner_status=$?
"$PYTHON_BIN" "$SNAPSHOT/control/aggregate.py" --campaign-root "$CAMPAIGN_ROOT" --allow-partial
if [[ "$runner_status" == 0 ]]; then
  "$PYTHON_BIN" "$SNAPSHOT/control/aggregate.py" --campaign-root "$CAMPAIGN_ROOT"
fi
if [[ -s "$CAMPAIGN_ROOT/summary/CAMPAIGN_COMPLETE" ]]; then
  echo "[launcher-complete] tag=$TAG summary=$CAMPAIGN_ROOT/summary/results.md"
  exit 0
fi
echo "[launcher-incomplete] runner_status=$runner_status summary=$CAMPAIGN_ROOT/summary/summary.json" >&2
echo "[resume] rerun the identical command with the same BATCH_TAG" >&2
exit 1
