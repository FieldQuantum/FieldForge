#!/usr/bin/env bash
set -euo pipefail

# For each checkpoint: one generation seed -> NequIP pre-relax -> exact 625 CIFs
# -> MACE-only LeMatBench without a second relaxation.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
SOURCE_ROOT="${SOURCE_ROOT:-$ROOT}"
: "${LEM_ROOT:?set LEM_ROOT to the LeMat-GenBench checkout}"
LEM_PYTHON="${LEM_PYTHON:-$LEM_ROOT/.venv-lemat-shared/bin/python}"
CONFIG="comprehensive_mace_hull_prerelaxed_cuda"

SAMPLE_SEED="${SAMPLE_SEED:-42}"
NUM_SAMPLES="${NUM_SAMPLES:-2500}"
CIF_TARGET="${CIF_TARGET:-625}"
RELAX_REQUEST="${RELAX_REQUEST:-650}"
RELAX_STEPS="${RELAX_STEPS:-200}"
RF_NUM_STEPS="${RF_NUM_STEPS:-150}"
RF_AA_COORDS="${RF_AA_COORDS:-0.0}"
SAMPLE_MODE="${SAMPLE_MODE:-regular}"
GPU_LIST_STR="${GPU_LIST:-0}"

PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT/outputs/lemat625_mace_seed${SAMPLE_SEED}}"
RUN_EXPORT="${RUN_EXPORT:-1}"
RUN_BENCH="${RUN_BENCH:-1}"
FORCE_EXPORT="${FORCE_EXPORT:-0}"
FORCE_BENCH="${FORCE_BENCH:-0}"
DRY_RUN="${DRY_RUN:-0}"
INPUT_MANIFEST="${INPUT_MANIFEST:-}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
FAIL_ON_CANDIDATE_ERROR="${FAIL_ON_CANDIDATE_ERROR:-1}"
MIN_MACE_COVERAGE="${MIN_MACE_COVERAGE:-0.8}"
ALLOW_UNBOUND_RESULT_CACHE="${ALLOW_UNBOUND_RESULT_CACHE:-0}"
WATCHDOG_RUNNER="${WATCHDOG_RUNNER:-$COMMON_ROOT/scripts/run_with_progress_watchdog.py}"
WATCHDOG_ENABLED="${WATCHDOG_ENABLED:-1}"
LOCAL_STALL_TIMEOUT_SECONDS="${LOCAL_STALL_TIMEOUT_SECONDS:-3600}"
BENCH_STALL_TIMEOUT_SECONDS="${BENCH_STALL_TIMEOUT_SECONDS:-3600}"
WATCHDOG_REPORT_SECONDS="${WATCHDOG_REPORT_SECONDS:-60}"
WATCHDOG_TERM_GRACE_SECONDS="${WATCHDOG_TERM_GRACE_SECONDS:-60}"
STAGE_MAX_ATTEMPTS="${STAGE_MAX_ATTEMPTS:-2}"
RELAX_PROGRESS_EVERY="${RELAX_PROGRESS_EVERY:-25}"

RUN_MANIFEST="$PIPELINE_ROOT/run_manifest.tsv"
SUMMARY_TSV="$PIPELINE_ROOT/results.tsv"
SUMMARY_MD="$PIPELINE_ROOT/results.md"
RESULTS_ROOT="$LEM_ROOT/results_final"
FAILURES_TSV="$PIPELINE_ROOT/failures.tsv"
FAILURE_HISTORY_TSV="$PIPELINE_ROOT/failure_history.tsv"
MISSING_RESULTS_TSV="$PIPELINE_ROOT/missing_results.tsv"

truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|y|Y) return 0 ;;
    *) return 1 ;;
  esac
}

run_guarded_stage() {
  local label="$1" stage="$2" timeout_seconds="$3" watchdog_dir="$4" attempt="$5"
  shift 5
  local status=0
  mkdir -p "$watchdog_dir"
  echo "[stage-attempt] label=$label stage=$stage attempt=$attempt/$STAGE_MAX_ATTEMPTS"
  if truthy "$WATCHDOG_ENABLED"; then
    "$PYTHON_BIN" "$WATCHDOG_RUNNER" \
      --label "${label}:${stage}:attempt${attempt}" \
      --log-file "$watchdog_dir/${stage}.log" \
      --status-file "$watchdog_dir/${stage}_attempt${attempt}.json" \
      --history-file "$watchdog_dir/history.jsonl" \
      --stall-timeout-seconds "$timeout_seconds" \
      --report-seconds "$WATCHDOG_REPORT_SECONDS" \
      --term-grace-seconds "$WATCHDOG_TERM_GRACE_SECONDS" \
      -- "$@" || status=$?
  else
    "$@" || status=$?
  fi
  if [[ "$status" -ne 0 ]]; then
    echo "[stage-attempt-failed] label=$label stage=$stage attempt=$attempt status=$status" >&2
  fi
  return "$status"
}

count_cifs() {
  local directory="$1"
  if [[ -d "$directory" ]]; then
    find "$directory" -maxdepth 1 -type f -name '*.cif' | wc -l | tr -d ' '
  else
    echo 0
  fi
}

resolve_checkpoint() {
  local checkpoint="$1"
  if [[ "$checkpoint" == /* ]]; then
    printf '%s\n' "$checkpoint"
  elif [[ -s "$ROOT/$checkpoint" ]]; then
    printf '%s\n' "$ROOT/$checkpoint"
  elif [[ -s "$SOURCE_ROOT/$checkpoint" ]]; then
    printf '%s\n' "$SOURCE_ROOT/$checkpoint"
  else
    printf '%s\n' "$ROOT/$checkpoint"
  fi
}

labels=()
checkpoints=()
declare -A seen_labels=()

add_candidate() {
  local label="$1"
  local checkpoint="$2"
  [[ -n "$label" && -n "$checkpoint" ]] || return 0
  if [[ ! "$label" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "[error] label may contain only letters, digits, dot, underscore, hyphen: $label" >&2
    exit 2
  fi
  if [[ -n "${seen_labels[$label]:-}" ]]; then
    echo "[error] duplicate candidate label: $label" >&2
    exit 2
  fi
  seen_labels[$label]=1
  labels+=("$label")
  checkpoints+=("$(resolve_checkpoint "$checkpoint")")
}

load_manifest() {
  local manifest="$1"
  [[ -s "$manifest" ]] || { echo "[error] missing manifest: $manifest" >&2; exit 2; }
  local label checkpoint rest
  while IFS=$'\t' read -r label checkpoint rest; do
    [[ -z "${label// }" || "$label" == \#* || "$label" == "label" ]] && continue
    add_candidate "$label" "$checkpoint"
  done < "$manifest"
}

if [[ -n "$INPUT_MANIFEST" ]]; then
  load_manifest "$INPUT_MANIFEST"
fi
if [[ "$#" -gt 0 && -f "$1" && "$1" != *=* ]]; then
  load_manifest "$1"
  shift
fi
for specification in "$@"; do
  if [[ "$specification" != *=* ]]; then
    echo "[error] candidate must be label=checkpoint, got: $specification" >&2
    exit 2
  fi
  add_candidate "${specification%%=*}" "${specification#*=}"
done

if [[ "${#labels[@]}" -eq 0 ]]; then
  cat >&2 <<'USAGE'
Usage:
  bash bash/run_single_seed625_mace_batch.sh candidates.tsv
  bash bash/run_single_seed625_mace_batch.sh label=/path/to/a.pt label2=/path/to/b.pt

TSV format: label<TAB>checkpoint
USAGE
  exit 2
fi
if (( RELAX_REQUEST < CIF_TARGET )); then
  echo "[error] RELAX_REQUEST=$RELAX_REQUEST must be >= CIF_TARGET=$CIF_TARGET" >&2
  exit 2
fi
if (( NUM_SAMPLES < RELAX_REQUEST )); then
  echo "[error] NUM_SAMPLES=$NUM_SAMPLES must be >= RELAX_REQUEST=$RELAX_REQUEST" >&2
  exit 2
fi
if [[ "$CIF_TARGET" -ne 625 ]]; then
  echo "[error] this protocol is fixed to exactly 625 benchmark CIFs" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[error] python not executable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -x "$LEM_PYTHON" ]]; then
  echo "[error] LeMatBench python not executable: $LEM_PYTHON" >&2
  exit 2
fi
if truthy "$WATCHDOG_ENABLED" && [[ ! -s "$WATCHDOG_RUNNER" ]]; then
  echo "[error] missing watchdog runner: $WATCHDOG_RUNNER" >&2
  exit 2
fi
if [[ ! "$STAGE_MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[error] STAGE_MAX_ATTEMPTS must be a positive integer" >&2
  exit 2
fi
if [[ ! "$RELAX_PROGRESS_EVERY" =~ ^[0-9]+$ ]]; then
  echo "[error] RELAX_PROGRESS_EVERY must be a non-negative integer" >&2
  exit 2
fi
if [[ ! -s "$LEM_ROOT/src/config/${CONFIG}.yaml" ]]; then
  echo "[error] missing MACE-only pre-relaxed config: $LEM_ROOT/src/config/${CONFIG}.yaml" >&2
  exit 2
fi
for checkpoint in "${checkpoints[@]}"; do
  [[ -s "$checkpoint" ]] || { echo "[error] missing checkpoint: $checkpoint" >&2; exit 2; }
done

read -r -a GPUS <<< "${GPU_LIST_STR//,/ }"
if [[ "${#GPUS[@]}" -eq 0 ]]; then
  echo "[error] GPU_LIST is empty" >&2
  exit 2
fi

mkdir -p "$PIPELINE_ROOT"
printf 'label\tcheckpoint\tgpu\texit_code\n' > "$FAILURES_TSV"
if [[ ! -s "$FAILURE_HISTORY_TSV" ]]; then
  printf 'timestamp_utc\tlabel\tcheckpoint\tgpu\texit_code\n' > "$FAILURE_HISTORY_TSV"
fi
printf 'label\tcheckpoint\tsample_seed\trf_aa_coords\tcif_dir\tbench_name\n' > "$RUN_MANIFEST"
for index in "${!labels[@]}"; do
  label="${labels[$index]}"
  checkpoint="${checkpoints[$index]}"
  cif_dir="$PIPELINE_ROOT/$label/cifs_625"
  bench_name="FieldForge_${label}_seed${SAMPLE_SEED}_625cif_mace_prerelaxed"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$checkpoint" "$SAMPLE_SEED" "$RF_AA_COORDS" "$cif_dir" \
    "$bench_name" >> "$RUN_MANIFEST"
done

latest_result() {
  local bench_name="$1"
  find "$RESULTS_ROOT" -maxdepth 1 -type f \
    -name "${bench_name}_${CONFIG}_*.json" -printf '%T@\t%p\n' 2>/dev/null \
    | sort -nr | head -n 1 | cut -f2-
}

valid_mace_result() {
  local result_json="$1"
  "$LEM_PYTHON" - "$result_json" "$MIN_MACE_COVERAGE" <<'PY'
import json
import math
import re
import sys

payload = json.load(open(sys.argv[1]))
minimum_coverage = float(sys.argv[2])
total_count = int(payload.get("validity_filtering", {}).get("total_input_structures", 0))
valid_count = int(payload.get("validity_filtering", {}).get("valid_structures", 0))
valid_rate = float(payload.get("validity_filtering", {}).get("validity_rate", float("nan")))
stability = str(payload.get("results", {}).get("stability", ""))
sun = str(payload.get("results", {}).get("sun", ""))
mean_match = re.search(
    r"'mean_e_above_hull_mace':\s*(?:np\.float64\()?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan)",
    stability,
)
count_match = re.search(r"'n_valid_structures_mace':\s*(\d+)", stability)
if total_count != 625 or not 0 < valid_count <= total_count or not mean_match or not count_match:
    raise SystemExit(1)
if not math.isfinite(valid_rate) or not math.isclose(
    valid_rate, valid_count / total_count, rel_tol=0.0, abs_tol=1e-8
):
    raise SystemExit(1)
mean_ehull = float(mean_match.group(1))
mace_count = int(count_match.group(1))
required_count = math.ceil(minimum_coverage * valid_count)
if not math.isfinite(mean_ehull) or not 0 <= mace_count <= valid_count or mace_count < required_count:
    raise SystemExit(1)

def named_count(name):
    match = re.search(rf"'{name}':\s*(\d+)", sun)
    if match is None:
        raise SystemExit(1)
    return int(match.group(1))

stable = named_count("stable_count")
metastable = named_count("metastable_count")
sun_count = named_count("sun_count")
msun_count = named_count("msun_count")
failed = named_count("failed_count")
if any(value < 0 or value > valid_count for value in (
    stable, metastable, sun_count, msun_count, failed
)):
    raise SystemExit(1)
if sun_count > stable or msun_count > metastable or stable + metastable > valid_count:
    raise SystemExit(1)
PY
}

cif_content_fingerprint() {
  local directory="$1"
  (
    cd "$directory"
    find . -maxdepth 1 -type f -name '*.cif' -print0 \
      | sort -z \
      | xargs -0 sha256sum
  ) | sha256sum | awk '{print $1}'
}

run_candidate() {
  local gpu="$1"
  local index="$2"
  local label="${labels[$index]}"
  local checkpoint="${checkpoints[$index]}"
  local candidate_root="$PIPELINE_ROOT/$label"
  local run_name="FieldForge_${label}_seed${SAMPLE_SEED}_relax${RELAX_REQUEST}"
  local report_dir="$candidate_root/local_eval"
  local relaxed_source="$report_dir/$run_name/relaxed_samples"
  local cif_dir="$candidate_root/cifs_625"
  local subset_manifest="$candidate_root/cifs_625_manifest.json"
  local input_signature_file="$candidate_root/input_signature.txt"
  local accepted_result_file="$candidate_root/accepted_mace_result.env"
  local bench_name="FieldForge_${label}_seed${SAMPLE_SEED}_625cif_mace_prerelaxed"
  local eval_warp_cache="$PIPELINE_ROOT/warp_cache/eval_gpu${gpu}"
  local lemat_warp_cache="$PIPELINE_ROOT/warp_cache/lemat_gpu${gpu}"
  mkdir -p "$candidate_root" "$eval_warp_cache" "$lemat_warp_cache"

  local expected_signature actual_signature checkpoint_sha signature_tmp
  checkpoint_sha="$(sha256sum "$checkpoint" | awk '{print $1}')"
  # v3: the local stage is `fieldforge eval -c configs/eval/strict625.yaml`
  # (core eval_dng). CIFs produced by the earlier stand-alone evaluator (v1/v2)
  # are deliberately not reusable under this signature.
  expected_signature="$(printf '%s\n' \
    "signature_version=3" \
    "evaluator=fieldforge_eval:configs/eval/strict625.yaml" \
    "checkpoint=$checkpoint" \
    "checkpoint_sha256=$checkpoint_sha" \
    "sample_seed=$SAMPLE_SEED" \
    "num_samples=$NUM_SAMPLES" \
    "relax_request=$RELAX_REQUEST" \
    "relax_steps=$RELAX_STEPS" \
    "rf_num_steps=$RF_NUM_STEPS" \
    "rf_aa_coords=$RF_AA_COORDS" \
    "rf_aa_lattice=${RF_AA_LATTICE:-0}" \
    "rf_aa_t0=${RF_AA_T0:-0}" \
    "rf_aa_power=${RF_AA_POWER:-1}" \
    "sample_mode=$SAMPLE_MODE")"
  if [[ -s "$input_signature_file" ]]; then
    actual_signature="$(cat "$input_signature_file")"
    if [[ "$actual_signature" != "$expected_signature" ]]; then
      echo "[error] label=$label was previously used with different inputs; " \
        "use a new label to prevent stale CIF/result reuse" >&2
      return 2
    fi
  fi

  echo "[candidate-start] gpu=$gpu label=$label checkpoint=$checkpoint"
  if truthy "$DRY_RUN"; then
    WARP_CACHE_PATH="$eval_warp_cache" \
      ROOT="$ROOT" PYTHON_BIN="$PYTHON_BIN" GPU="$gpu" CKPT="$checkpoint" \
      RUN_NAME="$run_name" REPORT_DIR="$report_dir" NUM_SAMPLES="$NUM_SAMPLES" \
      THERMO_COUNT="$RELAX_REQUEST" SAMPLE_SEED="$SAMPLE_SEED" \
      RELAX_STEPS="$RELAX_STEPS" RF_NUM_STEPS="$RF_NUM_STEPS" \
      RF_AA_COORDS="$RF_AA_COORDS" RF_AA_LATTICE="${RF_AA_LATTICE:-0}" \
      RF_AA_T0="${RF_AA_T0:-0}" RF_AA_POWER="${RF_AA_POWER:-1}" \
      SAMPLE_MODE="$SAMPLE_MODE" COMPUTE_WASSERSTEIN=0 DRY_RUN=1 bash "$COMMON_ROOT/bash/eval_local_ckpt.sh"
    WARP_CACHE_PATH="$lemat_warp_cache" \
      CIF_DIR="$cif_dir" BENCH_NAME="$bench_name" GPU="$gpu" CONFIG="$CONFIG" \
      BENCH_FAMILIES="sun stability" LEM_ROOT="$LEM_ROOT" LEM_PYTHON="$LEM_PYTHON" \
      DRY_RUN=1 bash "$COMMON_ROOT/bash/run_lematbench_cifs.sh"
    return 0
  fi
  signature_tmp="$candidate_root/.input_signature.tmp.$$"
  printf '%s\n' "$expected_signature" > "$signature_tmp"
  mv "$signature_tmp" "$input_signature_file"

  if truthy "$RUN_EXPORT"; then
    local have_source export_attempt export_valid export_status
    have_source="$(count_cifs "$relaxed_source")"
    if truthy "$FORCE_EXPORT" || [[ "$have_source" -lt "$CIF_TARGET" ]]; then
      export_valid=0
      for ((export_attempt = 1; export_attempt <= STAGE_MAX_ATTEMPTS; export_attempt++)); do
        echo "[export] label=$label gpu=$gpu samples=$NUM_SAMPLES relax_request=$RELAX_REQUEST seed=$SAMPLE_SEED attempt=$export_attempt/$STAGE_MAX_ATTEMPTS"
        export_status=0
        run_guarded_stage "$label" local_eval "$LOCAL_STALL_TIMEOUT_SECONDS" \
          "$candidate_root/watchdog" "$export_attempt" \
          env WARP_CACHE_PATH="$eval_warp_cache" \
          FIELDFORGE_RELAX_PROGRESS_EVERY="$RELAX_PROGRESS_EVERY" \
          ROOT="$ROOT" PYTHON_BIN="$PYTHON_BIN" GPU="$gpu" CKPT="$checkpoint" \
          RUN_NAME="$run_name" REPORT_DIR="$report_dir" NUM_SAMPLES="$NUM_SAMPLES" \
          THERMO_COUNT="$RELAX_REQUEST" SAMPLE_SEED="$SAMPLE_SEED" \
          RELAX_STEPS="$RELAX_STEPS" RF_NUM_STEPS="$RF_NUM_STEPS" \
          RF_AA_COORDS="$RF_AA_COORDS" RF_AA_LATTICE="${RF_AA_LATTICE:-0}" \
          RF_AA_T0="${RF_AA_T0:-0}" RF_AA_POWER="${RF_AA_POWER:-1}" \
          SAMPLE_MODE="$SAMPLE_MODE" COMPUTE_WASSERSTEIN=0 bash "$COMMON_ROOT/bash/eval_local_ckpt.sh" \
          || export_status=$?
        have_source="$(count_cifs "$relaxed_source")"
        if [[ "$have_source" -ge "$CIF_TARGET" ]]; then
          if [[ "$export_status" -ne 0 ]]; then
            echo "[export-artifact-recovered] label=$label attempt=$export_attempt status=$export_status cifs=$have_source" >&2
          fi
          export_valid=1
          break
        fi
        echo "[export-incomplete] label=$label attempt=$export_attempt status=$export_status cifs=$have_source/$CIF_TARGET" >&2
        if (( export_attempt < STAGE_MAX_ATTEMPTS )); then
          echo "[stage-retry] label=$label stage=local_eval next_attempt=$((export_attempt + 1))" >&2
        fi
      done
      if [[ "$export_valid" -ne 1 ]]; then
        echo "[error] label=$label produced only $have_source/$CIF_TARGET relaxed CIFs after retries" >&2
        return 1
      fi
    else
      echo "[export-skip] label=$label source_cifs=$have_source"
    fi

    have_source="$(count_cifs "$relaxed_source")"
    if [[ "$have_source" -lt "$CIF_TARGET" ]]; then
      echo "[error] label=$label produced only $have_source/$CIF_TARGET relaxed CIFs" >&2
      return 1
    fi
    "$PYTHON_BIN" "$COMMON_ROOT/scripts/build_exact_cif_subset.py" \
      --source "$relaxed_source" \
      --destination "$cif_dir" \
      --count "$CIF_TARGET" \
      --seed "$SAMPLE_SEED" \
      --manifest "$subset_manifest"
  fi

  local final_count
  final_count="$(count_cifs "$cif_dir")"
  if [[ "$final_count" -ne "$CIF_TARGET" ]]; then
    echo "[error] label=$label benchmark set has $final_count CIFs; expected $CIF_TARGET" >&2
    return 1
  fi

  local cif_fingerprint bench_signature
  cif_fingerprint="$(cif_content_fingerprint "$cif_dir")"
  bench_signature="$(printf '%s\n' \
    "$expected_signature" \
    "cif_fingerprint=$cif_fingerprint" \
    "benchmark_config=$CONFIG" \
    | sha256sum | awk '{print $1}')"

  if truthy "$RUN_BENCH"; then
    local existing accepted_signature accepted_result bench_attempt bench_valid bench_status acceptance_tmp
    local result_before result_before_sha result_after_sha result_is_new
    existing=""
    if [[ -s "$accepted_result_file" ]]; then
      accepted_signature="$(sed -n 's/^signature=//p' "$accepted_result_file" | head -n1)"
      accepted_result="$(sed -n 's/^result=//p' "$accepted_result_file" | head -n1)"
      if [[ "$accepted_signature" == "$bench_signature" && -s "$accepted_result" ]]; then
        existing="$accepted_result"
      else
        echo "[bench-cache-unbound] label=$label accepted record does not match current CIF/input signature" >&2
      fi
    elif truthy "$ALLOW_UNBOUND_RESULT_CACHE"; then
      existing="$(latest_result "$bench_name")"
      [[ -z "$existing" ]] || echo "[bench-cache-legacy] label=$label result=$existing" >&2
    fi
    if [[ -n "$existing" ]] && ! truthy "$FORCE_BENCH"; then
      if valid_mace_result "$existing"; then
        echo "[bench-skip] label=$label existing=$existing"
      else
        echo "[bench-rerun-invalid] label=$label invalid_or_low_coverage_existing=$existing" >&2
        existing=""
      fi
    fi
    if [[ -z "$existing" ]] || truthy "$FORCE_BENCH"; then
      bench_valid=0
      for ((bench_attempt = 1; bench_attempt <= STAGE_MAX_ATTEMPTS; bench_attempt++)); do
        echo "[bench] label=$label gpu=$gpu cifs=$final_count config=$CONFIG attempt=$bench_attempt/$STAGE_MAX_ATTEMPTS"
        bench_status=0
        result_before="$(latest_result "$bench_name")"
        result_before_sha=""
        if [[ -n "$result_before" && -s "$result_before" ]]; then
          result_before_sha="$(sha256sum "$result_before" | awk '{print $1}')"
        fi
        run_guarded_stage "$label" mace_benchmark "$BENCH_STALL_TIMEOUT_SECONDS" \
          "$candidate_root/watchdog" "$bench_attempt" \
          env WARP_CACHE_PATH="$lemat_warp_cache" \
          CIF_DIR="$cif_dir" BENCH_NAME="$bench_name" GPU="$gpu" CONFIG="$CONFIG" \
          BENCH_FAMILIES="sun stability" LEM_ROOT="$LEM_ROOT" LEM_PYTHON="$LEM_PYTHON" \
          bash "$COMMON_ROOT/bash/run_lematbench_cifs.sh" \
          || bench_status=$?
        existing="$(latest_result "$bench_name")"
        result_after_sha=""
        if [[ -n "$existing" && -s "$existing" ]]; then
          result_after_sha="$(sha256sum "$existing" | awk '{print $1}')"
        fi
        result_is_new=no
        if [[ "$existing" != "$result_before" || "$result_after_sha" != "$result_before_sha" ]]; then
          result_is_new=yes
        fi
        if [[ -n "$existing" && "$result_is_new" == yes ]] \
              && valid_mace_result "$existing"; then
          if [[ "$bench_status" -ne 0 ]]; then
            echo "[bench-artifact-recovered] label=$label attempt=$bench_attempt status=$bench_status result=$existing" >&2
          fi
          bench_valid=1
          acceptance_tmp="$candidate_root/.accepted_mace_result.tmp.$$"
          {
            echo "signature=$bench_signature"
            echo "cif_fingerprint=$cif_fingerprint"
            echo "result=$existing"
            echo "accepted_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
          } > "$acceptance_tmp"
          mv "$acceptance_tmp" "$accepted_result_file"
          break
        fi
        echo "[bench-invalid] label=$label attempt=$bench_attempt status=$bench_status result=${existing:-MISSING} new_result=$result_is_new" >&2
        if (( bench_attempt < STAGE_MAX_ATTEMPTS )); then
          echo "[stage-retry] label=$label stage=mace_benchmark next_attempt=$((bench_attempt + 1))" >&2
        fi
      done
      if [[ "$bench_valid" -ne 1 ]]; then
        echo "[error] LeMatBench did not produce a strict valid 625 result after retries: ${existing:-MISSING}" >&2
        return 1
      fi
    fi
  fi
  echo "[candidate-end] gpu=$gpu label=$label"
}

run_gpu_queue() {
  local gpu="$1"
  local queue_index="$2"
  local index
  for index in "${!labels[@]}"; do
    if (( index % ${#GPUS[@]} == queue_index )); then
      local candidate_status=0
      run_candidate "$gpu" "$index" || candidate_status=$?
      if [[ "$candidate_status" -ne 0 ]]; then
        {
          flock 9
          printf '%s\t%s\t%s\t%s\n' \
            "${labels[$index]}" "${checkpoints[$index]}" "$gpu" "$candidate_status" \
            >> "$FAILURES_TSV"
          printf '%s\t%s\t%s\t%s\t%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${labels[$index]}" \
            "${checkpoints[$index]}" "$gpu" "$candidate_status" \
            >> "$FAILURE_HISTORY_TSV"
        } 9>"$PIPELINE_ROOT/failures.lock"
        echo "[candidate-failed] gpu=$gpu label=${labels[$index]} status=$candidate_status" >&2
        if ! truthy "$CONTINUE_ON_ERROR"; then
          return "$candidate_status"
        fi
      fi
    fi
  done
}

echo "[config] candidates=${#labels[@]} seed=$SAMPLE_SEED gpus=$GPU_LIST_STR"
echo "[config] generate_pool=$NUM_SAMPLES relax_request=$RELAX_REQUEST final_cifs=$CIF_TARGET"
echo "[config] rf_num_steps=$RF_NUM_STEPS rf_aa_coords=$RF_AA_COORDS sample_mode=$SAMPLE_MODE"
echo "[config] LeMat=$CONFIG (MACE-only, pre-relaxed, no second relaxation)"
echo "[config] minimum_mace_coverage=$MIN_MACE_COVERAGE"
echo "[config] watchdog=$WATCHDOG_ENABLED attempts=$STAGE_MAX_ATTEMPTS local_stall=${LOCAL_STALL_TIMEOUT_SECONDS}s bench_stall=${BENCH_STALL_TIMEOUT_SECONDS}s"

pids=()
terminate_descendants() {
  local parent="$1" child
  while read -r child; do
    [[ -n "$child" ]] || continue
    terminate_descendants "$child"
    kill -TERM "$child" 2>/dev/null || true
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}
terminate_queues() {
  local pid
  for pid in "${pids[@]:-}"; do
    terminate_descendants "$pid"
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap terminate_queues INT TERM HUP
for queue_index in "${!GPUS[@]}"; do
  run_gpu_queue "${GPUS[$queue_index]}" "$queue_index" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
trap - INT TERM HUP
if [[ "$status" -ne 0 ]] && ! truthy "$CONTINUE_ON_ERROR"; then
  echo "[error] at least one GPU queue failed" >&2
  exit "$status"
fi

if truthy "$DRY_RUN"; then
  echo "[dry-run] preflight complete; no generation, relaxation, or benchmark was run"
elif truthy "$RUN_BENCH"; then
  "$PYTHON_BIN" "$COMMON_ROOT/scripts/summarize_lemat625_results.py" \
    --manifest "$RUN_MANIFEST" \
    --results-root "$RESULTS_ROOT" \
    --config "$CONFIG" \
    --output-tsv "$SUMMARY_TSV" \
    --output-md "$SUMMARY_MD" \
    --allow-missing \
    --allow-invalid \
    --missing-output "$MISSING_RESULTS_TSV"
  echo "[done] summary=$SUMMARY_MD"
else
  echo "[done] export-only; manifest=$RUN_MANIFEST"
fi

failure_count="$(tail -n +2 "$FAILURES_TSV" | wc -l | tr -d ' ')"
if [[ "$failure_count" -gt 0 ]]; then
  echo "[warning] candidate_failures=$failure_count details=$FAILURES_TSV" >&2
  if truthy "$FAIL_ON_CANDIDATE_ERROR"; then
    exit 1
  fi
fi
