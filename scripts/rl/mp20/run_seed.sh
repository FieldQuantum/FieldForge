#!/usr/bin/env bash
set -euo pipefail

: "${TRAIN_SEED:?set TRAIN_SEED}"
: "${TAG:?set TAG}"
: "${CAMPAIGN_ROOT:?set CAMPAIGN_ROOT}"
: "${SNAPSHOT:?set SNAPSHOT}"
: "${PYTHON_BIN:?set PYTHON_BIN}"
: "${DATA_ROOT:?set DATA_ROOT}"
: "${NEQUIP_COMPILE_PATH:?set NEQUIP_COMPILE_PATH}"
: "${THERMO_PPD:?set THERMO_PPD}"
: "${CACHE_ROOT:?set CACHE_ROOT}"
GPU="${FIELDFORGE_ASSIGNED_GPU:-${GPU:-}}"
[[ -n "$GPU" ]] || { echo "[error] missing assigned GPU" >&2; exit 2; }
case "$TRAIN_SEED" in
  42|101|157|211) ;;
  *) echo "[error] unregistered O06 RL seed=$TRAIN_SEED" >&2; exit 2 ;;
esac
RECIPE="O06"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "[error] invalid GPU=$GPU" >&2; exit 2; }

BASE_CHECKPOINT="$SNAPSHOT/checkpoints/backbones/dng_FF_sft-qb-onhull00/step_0025000.pt"
EXPECTED_BASE_SHA="aa1d7695e18bdaa61ddbd5b0cc1d98e7b4835c5d486755d7169c4555c43d1fed"
TRAIN="$SNAPSHOT/src/fieldforge/rl/train_rf_grpo.py"
TRAIN_MODULE="fieldforge.rl.train_rf_grpo"
STRICT625="$SNAPSHOT/scripts/rl/evaluation/strict625.py"
WATCHDOG="$SNAPSHOT/scripts/rl/evaluation/engine/scripts/run_with_progress_watchdog.py"
SELECTOR="$SNAPSHOT/control/select_strict625.py"

GROUP_ID="${RECIPE}_S${TRAIN_SEED}"
GROUP_ROOT="$CAMPAIGN_ROOT/groups/$GROUP_ID"
TRAIN_ROOT="$CAMPAIGN_ROOT/training/$GROUP_ID"
RL_OUT="$TRAIN_ROOT/o06_seed${TRAIN_SEED}_i1_40"
CHECKPOINT_ITERS="10,20,30,40"
AA_VALUES="0,4"

TRAIN_MAX_ATTEMPTS="${TRAIN_MAX_ATTEMPTS:-3}"
TRAIN_STALL_TIMEOUT_SECONDS="${TRAIN_STALL_TIMEOUT_SECONDS:-1800}"
TRAIN_WALL_TIMEOUT_SECONDS="${TRAIN_WALL_TIMEOUT_SECONDS:-604800}"
LOCAL_STALL_TIMEOUT_SECONDS="${LOCAL_STALL_TIMEOUT_SECONDS:-3600}"
BENCH_STALL_TIMEOUT_SECONDS="${BENCH_STALL_TIMEOUT_SECONDS:-3600}"
EVAL_STAGE_MAX_ATTEMPTS="${EVAL_STAGE_MAX_ATTEMPTS:-3}"
WATCHDOG_REPORT_SECONDS="${WATCHDOG_REPORT_SECONDS:-60}"
WATCHDOG_TERM_GRACE_SECONDS="${WATCHDOG_TERM_GRACE_SECONDS:-60}"
RELAX_PROGRESS_EVERY="${RELAX_PROGRESS_EVERY:-25}"
MIN_MACE_COVERAGE="${MIN_MACE_COVERAGE:-0.8}"
# Measured training peak 75,322 MiB + 1,024 MiB safety margin.
MIN_FREE_MIB="${MIN_FREE_MIB:-76346}"

for path in "$PYTHON_BIN" "$BASE_CHECKPOINT" "$TRAIN" "$STRICT625" "$WATCHDOG" "$SELECTOR" \
  "$SNAPSHOT/scripts/rl/evaluation/engine/bash/eval_local_ckpt.sh" \
  "$SNAPSHOT/SNAPSHOT_COMPLETE" "$SNAPSHOT/SOURCE_SHA256SUMS"; do
  [[ -s "$path" ]] || { echo "[error] missing dependency=$path" >&2; exit 3; }
done
(cd "$SNAPSHOT" && sha256sum -c SOURCE_SHA256SUMS >/dev/null) || {
  echo "[error] frozen source snapshot SHA validation failed" >&2; exit 3;
}
[[ "$(sha256sum "$BASE_CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_BASE_SHA" ]] || {
  echo "[error] DNG-FF-25k base checkpoint SHA mismatch" >&2; exit 3;
}

source "$SNAPSHOT/control/o06_args.sh"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  echo "[dry-run] group=$GROUP_ID gpu=$GPU"
  echo "[dry-run] route=DNG-FF-25k SFT EMA -> single-stage O06 RL"
  echo "[dry-run] seed=$TRAIN_SEED inner1 iter40 lr=$RL_LR eta=$RL_ETA_TYPE/$RL_ETA_FRAC/$RL_ETA_LAT KL=$RL_KL grad=$RL_GRAD_STEPS gclip=$RL_GRAD_CLIP ref=$RL_REF_REFRESH geo=$RL_GEOMETRY_LR_SCALE msunp=$RL_MSUN_PRODUCT"
  echo "[dry-run] evaluation=AA4 strict625 it10,20,30,40 selection; matched selected-checkpoint AA0 strict625"
  exit 0
fi

mkdir -p "$GROUP_ROOT" "$TRAIN_ROOT" "$GROUP_ROOT/watchdog"
exec > >(tee -a "$GROUP_ROOT/seed.log") 2>&1
echo "[seed-start] utc=$(date -u +%FT%TZ) group=$GROUP_ID gpu=$GPU"

unique_suffix() {
  printf '%s.%s.%s.%s\n' "$(hostname)" "$BASHPID" "$RANDOM" "$(date -u +%s%N)"
}

atomic_lines() {
  local path="$1"; shift
  local temporary="${path}.tmp.$(unique_suffix)"
  mkdir -p "$(dirname "$path")"
  printf '%s\n' "$@" > "$temporary"
  mv "$temporary" "$path"
}

event() {
  local unit="$1" state="$2" detail="${3:-}" target="$GROUP_ROOT/history.tsv"
  {
    flock 9
    [[ -s "$target" ]] || printf 'timestamp_utc\tunit\tstate\tdetail\n' >> "$target"
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$unit" "$state" "$detail" >> "$target"
  } 9>"$GROUP_ROOT/.history.lock"
}

expected_config="$(mktemp "$GROUP_ROOT/.group_config.expected.XXXXXX")"
trap 'rm -f "$expected_config"' EXIT
printf '%s\n' \
  "tag=$TAG" \
  "group_id=$GROUP_ID" \
  "training_route=DNG-FF-25k_SFT_EMA_to_single-stage_O06_RL" \
  "rl_recipe=$RECIPE" \
  "rl_seed=$TRAIN_SEED" \
  "rl_common=inner1_iter40_clip0.03_stability1_metastable2_stable1_compvalid1" \
  "lr=$RL_LR" "eta_type=$RL_ETA_TYPE" "eta_frac=$RL_ETA_FRAC" "eta_lat=$RL_ETA_LAT" \
  "kl=$RL_KL" "grad_steps=$RL_GRAD_STEPS" "grad_clip=$RL_GRAD_CLIP" \
  "ref_refresh=$RL_REF_REFRESH" "geometry_lr_scale=$RL_GEOMETRY_LR_SCALE" \
  "msun_product=$RL_MSUN_PRODUCT" \
  "rl_initialization=DNG-FF-25k_EMA" \
  "rl_candidates=$CHECKPOINT_ITERS" \
  "aa_values=$AA_VALUES" \
  "rl_selection=AA4_strict625_Combined_MSUN_Valid_earlier;AA0_matched_no_selection" \
  "strict625_sample_seed=21793" \
  "base_checkpoint_sha256=$EXPECTED_BASE_SHA" > "$expected_config"
if [[ -s "$GROUP_ROOT/group_config.env" ]]; then
  cmp -s "$expected_config" "$GROUP_ROOT/group_config.env" || {
    echo "[error] existing group protocol differs for $GROUP_ID" >&2; exit 4;
  }
else
  config_tmp="$GROUP_ROOT/.group_config.env.tmp.$(unique_suffix)"
  cp "$expected_config" "$config_tmp"
  mv "$config_tmp" "$GROUP_ROOT/group_config.env"
fi

free_mib() {
  nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '
}

wait_for_memory() {
  local free
  while true; do
    free="$(free_mib)"
    if (( free >= MIN_FREE_MIB )); then
      echo "[resource-ready] gpu=$GPU free_mib=$free required_mib=$MIN_FREE_MIB"
      return 0
    fi
    echo "[resource-wait] group=$GROUP_ID gpu=$GPU free_mib=$free required_mib=$MIN_FREE_MIB"
    sleep 60
  done
}

training_complete() {
  local stage="$1" output="$2" base_sha="$3"
  [[ -s "$output/diagnostics.jsonl" && -s "$output/run_config.json" \
     && -s "$output/checkpoints/training_state_latest.pt" ]] || return 1
  local iteration
  for iteration in 10 20 30 40; do
    [[ -s "$output/checkpoints/iter_$(printf '%06d' "$iteration").pt" ]] || return 1
  done
  "$PYTHON_BIN" - "$output/diagnostics.jsonl" "$output/run_config.json" "$base_sha" \
    "$stage" "$TRAIN_SEED" "$RECIPE" <<'PY' >/dev/null || return 1
import json
import math
import sys

diagnostics_path, config_path, base_sha, stage, train_seed, recipe = sys.argv[1:]
rows = [json.loads(line) for line in open(diagnostics_path) if line.strip()]
assert [int(row["iter"]) for row in rows] == list(range(40))
payload = json.load(open(config_path))
args = payload["args"]
common = {
    "max_iters": 40,
    "ckpt_every": 10,
    "batch_size": 96,
    "num_steps": 50,
    "frac_logprob_mode": "minimum_image",
    "global_anchor_kl_coef": 0.0,
    "grad_step_strategy": "stratified",
    "save_training_state": "true",
    "training_state_every": 1,
    "logp_mode": "per_step",
    "advantage_grouping": "batch",
    "reward_standardize": "true",
}
assert stage == "rl"
assert recipe == "O06"
expected = {
    "seed": int(train_seed), "base_sample_mode": "ema", "inner_epochs": 1,
    "clip_eps": 0.03,
    "w_stability": 1.0, "w_metastable": 2.0, "w_stable": 1.0,
    "w_comp_valid": 1.0, "nu_gate_compv": False,
    "lr": 8e-5, "eta_type": 0.15, "eta_frac": 0.15, "eta_lat": 0.15,
    "kl_coef": 5e-4, "grad_steps": 25, "grad_clip": 2.0,
    "ref_refresh_every": 5, "geometry_lr_scale": 1.0, "w_msun_product": 0.0,
}
for key, expected_value in {**common, **expected}.items():
    actual = args[key]
    if isinstance(expected_value, float):
        assert math.isclose(float(actual), expected_value, rel_tol=0.0, abs_tol=1e-12), (key, actual, expected_value)
    else:
        assert actual == expected_value, (key, actual, expected_value)
assert payload["reproducibility"]["base_checkpoint_sha256"] == base_sha
PY
}

run_training() {
  local stage="$1" output="$2" base_sha="$3"; shift 3
  if training_complete "$stage" "$output" "$base_sha"; then
    echo "[train-reuse] group=$GROUP_ID stage=$stage"
    return 0
  fi
  mkdir -p "$output/checkpoints" "$GROUP_ROOT/watchdog/$stage"
  local attempt status heartbeat
  local -a resume
  heartbeat="$output/heartbeat.json"
  for attempt in $(seq 1 "$TRAIN_MAX_ATTEMPTS"); do
    resume=()
    [[ -s "$output/checkpoints/training_state_latest.pt" ]] && resume=(--resume "$output/checkpoints/training_state_latest.pt")
    wait_for_memory
    status=0
    event "$stage" START "attempt=$attempt,resume=${#resume[@]}"
    CUDA_VISIBLE_DEVICES="$GPU" XDG_CACHE_HOME="$CACHE_ROOT" \
      HF_HOME="$CACHE_ROOT/huggingface" TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      PYTHONPATH="$SNAPSHOT/src" PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" "$WATCHDOG" \
        --label "$TAG:$GROUP_ID:$stage:attempt$attempt" \
        --log-file "$GROUP_ROOT/watchdog/$stage/train.log" \
        --status-file "$GROUP_ROOT/watchdog/$stage/attempt${attempt}.json" \
        --history-file "$GROUP_ROOT/watchdog/$stage/history.jsonl" --heartbeat-file "$heartbeat" \
        --stall-timeout-seconds "$TRAIN_STALL_TIMEOUT_SECONDS" \
        --wall-timeout-seconds "$TRAIN_WALL_TIMEOUT_SECONDS" --report-seconds "$WATCHDOG_REPORT_SECONDS" \
        --term-grace-seconds "$WATCHDOG_TERM_GRACE_SECONDS" -- \
        "$PYTHON_BIN" -m "$TRAIN_MODULE" --output_dir "$output" --max_iters 40 --heartbeat_file "$heartbeat" \
          "${resume[@]}" "$@" || status=$?
    if training_complete "$stage" "$output" "$base_sha"; then
      event "$stage" COMPLETE "attempt=$attempt"
      atomic_lines "$output/TRAIN_COMPLETE" "stage=$stage" "completed_utc=$(date -u +%FT%TZ)"
      return 0
    fi
    event "$stage" RETRY "attempt=$attempt,status=$status"
  done
  event "$stage" FAILED "attempts=$TRAIN_MAX_ATTEMPTS"
  return 1
}

strict_marker_complete() {
  local marker="$1" manifest="$2" aa="$3"
  [[ -s "$marker" && -s "$manifest" ]] || return 1
  "$PYTHON_BIN" - "$marker" "$manifest" "$aa" <<'PY' >/dev/null || return 1
import hashlib
import json
import math
from pathlib import Path
import sys

marker, manifest, expected_aa = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
validation = json.loads(marker.read_text())
def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
manifest_rows = {}
for line in manifest.read_text().splitlines():
    fields = line.split("\t")
    if fields and fields[0] not in ("", "label") and not fields[0].startswith("#"):
        manifest_rows[fields[0]] = Path(fields[1]).resolve()
assert set(validation.get("candidates", {})) == set(manifest_rows)
for label, metrics in validation["candidates"].items():
    checkpoint = manifest_rows[label]
    assert checkpoint.is_file()
    checkpoint_sha = sha256_file(checkpoint)
    signature = {}
    for line in Path(metrics["input_signature"]).read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            signature[key] = value
    assert Path(signature["checkpoint"]).resolve() == checkpoint
    assert signature["checkpoint_sha256"] == checkpoint_sha
    assert int(signature["sample_seed"]) == 21793
    assert int(signature["num_samples"]) == 2500
    assert int(signature["relax_request"]) == 650
    assert signature["signature_version"] == "3"
    assert int(signature["relax_steps"]) == 200
    assert int(signature["rf_num_steps"]) == 150
    assert math.isclose(float(signature["rf_aa_coords"]), expected_aa, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(float(signature["rf_aa_lattice"]), 0.0, rel_tol=0, abs_tol=1e-12)
    assert signature["sample_mode"] == "regular"
    assert int(metrics["total"]) == 625 and int(metrics["cif_count"]) == 625
    assert math.isfinite(float(metrics["mean_ehull_mace"]))
    assert 0 <= int(metrics["sun_count"]) <= int(metrics["stable"])
    assert 0 <= int(metrics["msun_count"]) <= int(metrics["metastable_inclusive"])
PY
}

make_manifest() {
  local path="$1" prefix="$2" output="$3" temporary iteration
  temporary="${path}.tmp.$(unique_suffix)"
  mkdir -p "$(dirname "$path")"
  printf 'label\tcheckpoint\n' > "$temporary"
  for iteration in ${CHECKPOINT_ITERS//,/ }; do
    printf '%s_it%03d\t%s/checkpoints/iter_%06d.pt\n' \
      "$prefix" "$iteration" "$output" "$iteration" >> "$temporary"
  done
  mv "$temporary" "$path"
}

make_single_manifest() {
  local path="$1" label="$2" checkpoint="$3" temporary
  temporary="${path}.tmp.$(unique_suffix)"
  mkdir -p "$(dirname "$path")"
  printf 'label\tcheckpoint\n%s\t%s\n' "$label" "$checkpoint" > "$temporary"
  mv "$temporary" "$path"
}

run_strict625() {
  local manifest="$1" pipeline="$2" marker="$3" aa="$4" status=0
  if strict_marker_complete "$marker" "$manifest" "$aa"; then
    echo "[eval-reuse] group=$GROUP_ID aa=$aa"
    return 0
  fi
  mkdir -p "$pipeline"
  wait_for_memory
  event strict625 START "aa=$aa"
  SAMPLE_MODE=regular XDG_CACHE_HOME="$CACHE_ROOT" HF_HOME="$CACHE_ROOT/huggingface" \
    TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
    LOCAL_STALL_TIMEOUT_SECONDS="$LOCAL_STALL_TIMEOUT_SECONDS" \
    BENCH_STALL_TIMEOUT_SECONDS="$BENCH_STALL_TIMEOUT_SECONDS" \
    WATCHDOG_REPORT_SECONDS="$WATCHDOG_REPORT_SECONDS" WATCHDOG_TERM_GRACE_SECONDS="$WATCHDOG_TERM_GRACE_SECONDS" \
    RELAX_PROGRESS_EVERY="$RELAX_PROGRESS_EVERY" \
    "$PYTHON_BIN" "$STRICT625" --manifest "$manifest" --gpus "$GPU" --pipeline-root "$pipeline" \
      --sample-seed 21793 --aa-coords "$aa" --aa-lattice 0 --rf-steps 150 \
      --min-mace-coverage "$MIN_MACE_COVERAGE" --max-attempts "$EVAL_STAGE_MAX_ATTEMPTS" \
      --continue-on-error --completion-marker "$marker" || status=$?
  if [[ "$status" == 0 ]] && strict_marker_complete "$marker" "$manifest" "$aa"; then
    event strict625 COMPLETE "aa=$aa"
    return 0
  fi
  event strict625 INCOMPLETE "aa=$aa,status=$status"
  return 1
}

run_training rl "$RL_OUT" "$EXPECTED_BASE_SHA" "${o06_args[@]}"

AA4_PREFIX="${TAG}_${GROUP_ID}_AA4"
AA4_MANIFEST="$GROUP_ROOT/manifests/rl_aa4.tsv"
AA4_PIPELINE="$GROUP_ROOT/evaluation/rl_aa4"
AA4_MARKER="$AA4_PIPELINE/STRICT_COMPLETE.json"
AA4_SELECTION_DIR="$GROUP_ROOT/selection/rl_aa4"

if ! strict_marker_complete "$AA4_MARKER" "$AA4_MANIFEST" 4; then
  make_manifest "$AA4_MANIFEST" "$AA4_PREFIX" "$RL_OUT"
  run_strict625 "$AA4_MANIFEST" "$AA4_PIPELINE" "$AA4_MARKER" 4
fi
"$PYTHON_BIN" "$SELECTOR" --validation "$AA4_MARKER" --manifest "$AA4_MANIFEST" \
  --prefix "$AA4_PREFIX" --iters "$CHECKPOINT_ITERS" --aa-coords 4 --output-dir "$AA4_SELECTION_DIR"
# shellcheck disable=SC1090
source "$AA4_SELECTION_DIR/selected.env"
AA4_SELECTED_ITER="$SELECTED_ITER"
AA4_SELECTED_CHECKPOINT="$SELECTED_CHECKPOINT"
AA4_SELECTED_CHECKPOINT_SHA256="$SELECTED_CHECKPOINT_SHA256"
AA4_SELECTED_MSUN="$SELECTED_MSUN"
AA4_SELECTED_SUN="$SELECTED_SUN"
AA4_SELECTED_COMBINED="$SELECTED_COMBINED"
[[ -s "$AA4_SELECTED_CHECKPOINT" \
   && "$(sha256sum "$AA4_SELECTED_CHECKPOINT" | awk '{print $1}')" == "$AA4_SELECTED_CHECKPOINT_SHA256" ]] || {
  echo "[error] O06 RL AA4 winner binding failed" >&2; exit 6;
}
strict_marker_complete "$AA4_MARKER" "$AA4_MANIFEST" 4 || {
  echo "[error] final AA4 strict625 validation failed" >&2; exit 6;
}

AA0_PREFIX="${TAG}_${GROUP_ID}_AA4SELECTED_AA0"
AA0_MANIFEST="$GROUP_ROOT/manifests/rl_aa4selected_aa0.tsv"
AA0_PIPELINE="$GROUP_ROOT/evaluation/rl_aa4selected_aa0"
AA0_MARKER="$AA0_PIPELINE/STRICT_COMPLETE.json"
make_single_manifest "$AA0_MANIFEST" "$AA0_PREFIX" "$AA4_SELECTED_CHECKPOINT"
if ! strict_marker_complete "$AA0_MARKER" "$AA0_MANIFEST" 0; then
  run_strict625 "$AA0_MANIFEST" "$AA0_PIPELINE" "$AA0_MARKER" 0
fi
strict_marker_complete "$AA0_MARKER" "$AA0_MANIFEST" 0 || {
  echo "[error] matched AA0 strict625 validation failed" >&2; exit 6;
}

completion_lines=(
  "selection_schedule=AA4"
  "aa4_selected_iter=$AA4_SELECTED_ITER"
  "aa4_selected_checkpoint=$AA4_SELECTED_CHECKPOINT"
  "aa4_selected_checkpoint_sha256=$AA4_SELECTED_CHECKPOINT_SHA256"
  "aa4_selected_msun=$AA4_SELECTED_MSUN"
  "aa4_selected_sun=$AA4_SELECTED_SUN"
  "aa4_selected_combined=$AA4_SELECTED_COMBINED"
  "aa4_strict625=$AA4_MARKER"
  "aa4_selection=$AA4_SELECTION_DIR/selection.json"
  "aa0_evaluated_iter=$AA4_SELECTED_ITER"
  "aa0_evaluated_checkpoint=$AA4_SELECTED_CHECKPOINT"
  "aa0_evaluated_checkpoint_sha256=$AA4_SELECTED_CHECKPOINT_SHA256"
  "aa0_strict625=$AA0_MARKER"
  "aa0_selection=none"
)

atomic_lines "$GROUP_ROOT/GROUP_COMPLETE" \
  "tag=$TAG" "group_id=$GROUP_ID" "completed_utc=$(date -u +%FT%TZ)" \
  "training_route=DNG-FF-25k_SFT_EMA_to_single-stage_O06_RL" \
  "base_checkpoint=$BASE_CHECKPOINT" "base_checkpoint_sha256=$EXPECTED_BASE_SHA" \
  "rl_recipe=$RECIPE" "rl_seed=$TRAIN_SEED" "rl_initialization=EMA" \
  "rl_checkpoint_mode=regular" "rl_output=$RL_OUT" \
  "lr=$RL_LR" "eta_type=$RL_ETA_TYPE" "eta_frac=$RL_ETA_FRAC" "eta_lat=$RL_ETA_LAT" \
  "kl=$RL_KL" "grad_steps=$RL_GRAD_STEPS" "grad_clip=$RL_GRAD_CLIP" \
  "ref_refresh=$RL_REF_REFRESH" "geometry_lr_scale=$RL_GEOMETRY_LR_SCALE" \
  "msun_product=$RL_MSUN_PRODUCT" "${completion_lines[@]}"
echo "[branch-complete] group=$GROUP_ID AA4 selection and matched AA0 evaluation complete"
