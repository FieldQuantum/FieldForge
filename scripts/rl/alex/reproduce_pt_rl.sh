#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$ROOT"

RECIPE="${1:?usage: scripts/rl/alex/reproduce_pt_rl.sh RECIPE SEED GPU}"
SEED="${2:?usage: scripts/rl/alex/reproduce_pt_rl.sh RECIPE SEED GPU}"
GPU="${3:?usage: scripts/rl/alex/reproduce_pt_rl.sh RECIPE SEED GPU}"
[[ "$SEED" =~ ^[0-3]$ ]] || { echo "[error] seed must be 0..3" >&2; exit 2; }
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "[error] GPU must be an integer" >&2; exit 2; }

PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python3)"
RAW_BASE="${RAW_BASE:-}"
RESCUE_BASE="${RESCUE_BASE:-}"
DATA_ROOT="${DATA_ROOT:-}"
NEQUIP="${NEQUIP:-}"
PPD="${PPD:-}"
ELEMENT_INIT_AUDIT="${ELEMENT_INIT_AUDIT:-}"
ELEMENT_INIT_LABEL="A1-HIGH-GUARD-s0-it225"

# Strict A1-HIGH-GUARD defaults with minimum-image.
STAGE=1
BASE="$RAW_BASE"
MAX_ITERS=300
REQUIRED_ITERS=(50 100 150 180 200 210 220 225 230 250 275 300)
CKPT_ITERS="50,100,150,180,200,210,220,225,230,250,275,300"
BATCH=64
LR=1e-4
KL=0.001
KL_SKIP=10.0
REFRESH=0
CLIP=0.01
INNER=2
GRAD_STEPS=8
GRAD_STRATEGY=random
GRAD_CLIP=1.0
LOGP=trajectory
ADV_GROUP=natoms
REWARD_STD=false
RELAX_STEPS=5
DEEP_STEPS=0
STAB_HI=1.0
STAB_LO=0.0
W_STABILITY=1.0
W_META=2.0
W_STABLE=0.0
W_PRODUCT=0.0
W_CREATIVITY=1.0
W_COMP_DIV=0.5
W_STRUCT_DIV=0.1
W_COMP_VALID=0.5
W_ELEMENT=0.0
NU_GATE=0

case "$RECIPE" in
  S1-C015) CLIP=0.015 ;;
  S1-C020) CLIP=0.020 ;;
  S1-C030) CLIP=0.030 ;;
  S1-I3C010) INNER=3; CLIP=0.010 ;;
  S1-I3C015) INNER=3; CLIP=0.015 ;;
  S1-I3C020) INNER=3; CLIP=0.020 ;;
  R-A1-FIX|R-A1-R5|R-A1-R5-E050|R-A1-R5-E100|R-S2-FIX|R-S2-R5)
    STAGE=2
    BASE="$RESCUE_BASE"
    MAX_ITERS=40
    REQUIRED_ITERS=(5 10 15 20 30 40)
    CKPT_ITERS="5,10,15,20,30,40"
    LR=2e-5
    KL=0.005
    REFRESH=0
    RELAX_STEPS=50
    DEEP_STEPS=200
    ;;
  *) echo "[error] unknown recipe: $RECIPE" >&2; exit 2 ;;
esac

case "$RECIPE" in
  R-A1-R5) KL=0.001; KL_SKIP=5.0; REFRESH=5 ;;
  R-A1-R5-E050)
    KL=0.001; KL_SKIP=5.0; REFRESH=5; W_ELEMENT=0.50
    ;;
  R-A1-R5-E100)
    KL=0.001; KL_SKIP=5.0; REFRESH=5; W_ELEMENT=1.00
    ;;
  R-S2-FIX|R-S2-R5)
    BATCH=80
    KL_SKIP=5.0
    CLIP=0.03
    INNER=1
    GRAD_STEPS=20
    GRAD_STRATEGY=stratified
    GRAD_CLIP=2.0
    LOGP=per_step
    ADV_GROUP=batch
    REWARD_STD=true
    STAB_HI=3.0
    W_STABILITY=0.0
    W_META=0.0
    W_PRODUCT=5.0
    W_CREATIVITY=1.5
    W_COMP_DIV=1.25
    W_STRUCT_DIV=0.25
    W_COMP_VALID=1.0
    NU_GATE=1
    ;;
esac
if [[ "$RECIPE" == R-S2-R5 ]]; then
  KL=0.001
  REFRESH=5
fi

if (( STAGE == 1 )); then
  CAMPAIGN_NAME="${CAMPAIGN_NAME:-alex_mi_clipinner24_20260811_r1}"
else
  CAMPAIGN_NAME="${CAMPAIGN_NAME:-alex_a1it225_mi_rescue24_20260811_r1}"
fi
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$ROOT/artifacts}"
CAMPAIGN="$ARTIFACT_ROOT/$CAMPAIGN_NAME"
RUN="${RECIPE}_s${SEED}"
OUT="$CAMPAIGN/runtime/training/$RUN"
STATE="$OUT/checkpoints/training_state_latest.pt"
TRAIN_COMPLETE="$OUT/TRAIN_COMPLETE"

print_config() {
  echo "[dense48] run=$RUN stage=$STAGE gpu=$GPU base=$BASE"
  echo "[dense48] minimum_image logp=$LOGP grouping=$ADV_GROUP inner=$INNER clip=$CLIP batch=$BATCH"
  echo "[dense48] lr=$LR kl=$KL refresh=$REFRESH relax=${RELAX_STEPS}+${DEEP_STEPS} product=$W_PRODUCT element=$W_ELEMENT"
  echo "[dense48] checkpoints=${REQUIRED_ITERS[*]} MP20_reference no_global_anchor"
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  print_config
  exit 0
fi

[[ -x "$PYTHON_BIN" ]] || { echo "[error] missing Python: $PYTHON_BIN" >&2; exit 2; }
[[ -n "$BASE" ]] || {
  if (( STAGE == 1 )); then
    echo "[error] set RAW_BASE to the PT backbone checkpoint" >&2
  else
    echo "[error] set RESCUE_BASE to the selected Stage-1 checkpoint" >&2
  fi
  exit 2
}
[[ -n "$DATA_ROOT" ]] || { echo "[error] set DATA_ROOT to the MP20 dataset directory" >&2; exit 2; }
[[ -n "$NEQUIP" ]] || { echo "[error] set NEQUIP to the compiled NequIP model glob" >&2; exit 2; }
[[ -n "$PPD" ]] || { echo "[error] set PPD to the MP2020 phase-diagram pickle" >&2; exit 2; }
[[ -s "$BASE" ]] || { echo "[error] missing base checkpoint: $BASE" >&2; exit 2; }
[[ -d "$DATA_ROOT/raw" ]] || { echo "[error] missing MP20 reference: $DATA_ROOT" >&2; exit 2; }
compgen -G "$NEQUIP" >/dev/null || { echo "[error] NEQUIP matched no files: $NEQUIP" >&2; exit 2; }
[[ -s "$PPD" ]] || { echo "[error] missing MP20 phase diagram: $PPD" >&2; exit 2; }
if [[ "$W_ELEMENT" != 0.0 ]]; then
  [[ -s "$ELEMENT_INIT_AUDIT" ]] || { echo "[error] missing element initializer: $ELEMENT_INIT_AUDIT" >&2; exit 2; }
fi

complete=1
for iteration in "${REQUIRED_ITERS[@]}"; do
  [[ -s "$OUT/checkpoints/iter_$(printf '%06d' "$iteration").pt" ]] || complete=0
done
if (( complete )) && [[ -s "$TRAIN_COMPLETE" ]]; then
  echo "[dense48] already complete: $RUN"
  exit 0
fi

if [[ -d "$OUT" && ! -s "$STATE" ]]; then
  archive="$CAMPAIGN/runtime/archive/nonresumable/${RUN}_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$(dirname "$archive")"
  mv "$OUT" "$archive"
  echo "[dense48] archived non-resumable output: $archive"
fi
RESUME_ARGS=()
if [[ -s "$STATE" ]]; then
  RESUME_ARGS=(--resume "$STATE")
  echo "[dense48] resuming from $STATE"
fi
mkdir -p "$OUT/checkpoints" "$OUT/launch_attempts"

exec 9>"/tmp/fieldforge_alex_pt_rl_gpu${GPU}.lock"
flock 9
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export FIELDFORGE_RELAX_PROGRESS_EVERY="${FIELDFORGE_RELAX_PROGRESS_EVERY:-1}"

SOURCE_SHA="$({
  find src/fieldforge -type f -name '*.py' -print0
  printf '%s\0' \
    scripts/rl/alex/reproduce_pt_rl.sh \
    scripts/rl/alex/evaluate_pt_rl.sh \
    scripts/rl/evaluation/strict625.py \
    configs/eval/strict625.yaml
} | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')"
if [[ -n "${EXPECTED_SOURCE_SHA:-}" && "$SOURCE_SHA" != "$EXPECTED_SOURCE_SHA" ]]; then
  echo "[error] source changed after campaign initialization" >&2
  exit 21
fi
BASE_SHA="$(sha256sum "$BASE" | awk '{print $1}')"
ATTEMPT="$OUT/launch_attempts/$(date -u +%Y%m%dT%H%M%SZ).env"
{
  printf 'campaign=%s\nrun=%s\nrecipe=%s\nstage=%s\nseed=%s\ngpu=%s\n' \
    "$CAMPAIGN_NAME" "$RUN" "$RECIPE" "$STAGE" "$SEED" "$GPU"
  printf 'source_sha256=%s\nbase_sha256=%s\nstarted_utc=%s\n' \
    "$SOURCE_SHA" "$BASE_SHA" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$ATTEMPT"

NU_ARGS=()
if (( NU_GATE )); then NU_ARGS=(--nu_gate_bonus --nu_gate_compv); fi
ELEMENT_ARGS=()
if [[ "$W_ELEMENT" != 0.0 ]]; then
  ELEMENT_ARGS=(
    --element_coverage_ema_decay 0.95
    --element_coverage_reward_scale 1.0
    --element_coverage_init_audit "$ELEMENT_INIT_AUDIT"
    --element_coverage_init_label "$ELEMENT_INIT_LABEL"
  )
fi

print_config
set +e
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_BIN" -m fieldforge.rl.train_rf_grpo \
  --base_ckpt "$BASE" --base_sample_mode regular --seed "$SEED" \
  --data_root "$DATA_ROOT" --dataset_name mp20 \
  --nequip_compile_path "$NEQUIP" --thermo_ppd "$PPD" --output_dir "$OUT" \
  --batch_size "$BATCH" --num_steps 50 --eta 0.2 --eta_type 0.2 --eta_frac 0.2 --eta_lat 0.2 \
  --lr "$LR" --outer_lr_schedule constant \
  --kl_coef "$KL" --kl_skip_threshold "$KL_SKIP" --ref_refresh_every "$REFRESH" \
  --global_anchor_ckpt "" --global_anchor_kl_coef 0.0 \
  --clip_eps "$CLIP" --inner_epochs "$INNER" --behavior_kl_target 0.0 \
  --grad_steps "$GRAD_STEPS" --grad_step_strategy "$GRAD_STRATEGY" \
  --grad_step_late_frac 0.5 --grad_clip "$GRAD_CLIP" --geometry_lr_scale 1.0 \
  --frac_logprob_mode minimum_image --logp_mode "$LOGP" --normalize_logp true \
  --advantage_grouping "$ADV_GROUP" --reward_standardize "$REWARD_STD" \
  --reward_backend standard --reward_relax_steps "$RELAX_STEPS" --reward_relax_mode batch \
  --reward_relax_deep_steps "$DEEP_STEPS" --reward_relax_deep_cutoff 0.15 \
  --reward_min_dist 0.5 --reward_ehull_floor -0.5 \
  --reward_guard_min_volume 1e-3 --reward_guard_min_volume_per_atom 1e-3 \
  --reward_guard_min_singular_value 1e-3 --reward_guard_max_condition_number 1e6 \
  --reward_guard_min_normalized_gram_det 1e-8 \
  --reward_meta_tau_start 0.1 --reward_meta_tau_end 0.1 --reward_meta_tau_anneal_iters 0 \
  --reward_soft_meta_margin 0.2 --reward_stab_clip_hi "$STAB_HI" --reward_stab_clip_lo "$STAB_LO" \
  --reward_creativity_mode amd --reward_validity_mode smact \
  --comp_diversity_mode element_fraction --amd_k 100 \
  --w_stability "$W_STABILITY" --w_metastable "$W_META" --w_soft_metastable 0.0 \
  --w_msun_product "$W_PRODUCT" --w_stable "$W_STABLE" --w_creativity "$W_CREATIVITY" \
  --w_comp_diversity "$W_COMP_DIV" --w_struct_diversity "$W_STRUCT_DIV" \
  --w_comp_valid "$W_COMP_VALID" --w_element_coverage "$W_ELEMENT" --ref_subsample 30000 \
  --max_iters "$MAX_ITERS" --ckpt_every 50 --ckpt_iters "$CKPT_ITERS" \
  --save_best_checkpoints false --save_training_state true --training_state_every 1 \
  --heartbeat_file "$OUT/heartbeat.json" \
  "${ELEMENT_ARGS[@]}" "${NU_ARGS[@]}" "${RESUME_ARGS[@]}" \
  2>&1 | tee -a "$OUT/train.log"
status="${PIPESTATUS[0]}"
set -e
(( status == 0 )) || exit "$status"

for iteration in "${REQUIRED_ITERS[@]}"; do
  checkpoint="$OUT/checkpoints/iter_$(printf '%06d' "$iteration").pt"
  [[ -s "$checkpoint" ]] || { echo "[error] missing checkpoint: $checkpoint" >&2; exit 4; }
done
[[ -s "$STATE" ]] || { echo "[error] missing final training state" >&2; exit 4; }

OUT="$OUT" STATE="$STATE" MAX_ITERS="$MAX_ITERS" W_ELEMENT="$W_ELEMENT" "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path
import torch

out = Path(os.environ["OUT"])
expected = int(os.environ["MAX_ITERS"])
state = torch.load(os.environ["STATE"], map_location="cpu", weights_only=False)
if int(state.get("iter", -1)) != expected:
    raise SystemExit(f"training state iter={state.get('iter')} expected={expected}")
rows = [json.loads(line) for line in (out / "diagnostics.jsonl").read_text().splitlines() if line.strip()]
if [int(row.get("iter", -1)) for row in rows] != list(range(expected)):
    raise SystemExit("diagnostics are not a strict contiguous sequence")
if float(os.environ["W_ELEMENT"]) > 0 and "element_coverage_state" not in state:
    raise SystemExit("element reward run is missing its EMA state")
PY

tmp="$TRAIN_COMPLETE.tmp.$$"
printf 'recipe=%s\nstage=%s\nseed=%s\nfinal_iter=%s\nsource_sha256=%s\nbase_sha256=%s\n' \
  "$RECIPE" "$STAGE" "$SEED" "$MAX_ITERS" "$SOURCE_SHA" "$BASE_SHA" > "$tmp"
mv "$tmp" "$TRAIN_COMPLETE"
echo "[dense48] TRAIN_COMPLETE run=$RUN"
