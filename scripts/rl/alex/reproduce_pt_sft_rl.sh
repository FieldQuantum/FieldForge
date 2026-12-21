#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$ROOT"

RECIPE="${1:?usage: scripts/rl/alex/reproduce_pt_sft_rl.sh RECIPE SEED GPU}"
SEED="${2:?usage: scripts/rl/alex/reproduce_pt_sft_rl.sh RECIPE SEED GPU}"
GPU="${3:?usage: scripts/rl/alex/reproduce_pt_sft_rl.sh RECIPE SEED GPU}"
[[ "$RECIPE" =~ ^(DNG-O06|DNG-O07|ALEX-C030|HYBRID-QD)$ ]] || {
  echo "[error] unknown recipe=$RECIPE" >&2; exit 2;
}
[[ "$SEED" =~ ^[0-3]$ ]] || { echo "[error] seed must be 0..3" >&2; exit 2; }
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "[error] GPU must be an integer" >&2; exit 2; }

PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="$(command -v python3)"
BASE="${BASE:-}"
EXPECTED_BASE_SHA="d97dfbb9177b40cfde96dde05c3b52255f9beac8130db34de34da210d8c173d8"
DATA_ROOT="${DATA_ROOT:-}"
NEQUIP="${NEQUIP:-}"
PPD="${PPD:-}"
INIT_SAMPLES="${INIT_SAMPLES:-}"
CAMPAIGN_NAME="${CAMPAIGN_NAME:-alex_sft50k_stage1_long4_20260902_r1}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-$ROOT/artifacts}"
CAMPAIGN="$ARTIFACT_ROOT/$CAMPAIGN_NAME"
RUN="${RECIPE}_s${SEED}"
OUT="$CAMPAIGN/runtime/training/$RUN"
STATE="$OUT/checkpoints/training_state_latest.pt"
TRAIN_COMPLETE="$OUT/TRAIN_COMPLETE"

MAX_ITERS=300
REQUIRED_ITERS=(10 20 30 40 50 75 100 150 200 225 250 275 300)
CKPT_ITERS="10,20,30,40,50,75,100,150,200,225,250,275,300"
BASE_MODE=ema
BATCH=96
ETA=0.15
LR=8e-5
KL=5e-4
KL_SKIP=5.0
REFRESH=5
CLIP=0.03
INNER=1
GRAD_STEPS=25
GRAD_STRATEGY=stratified
GRAD_CLIP=2.0
LOGP=per_step
ADV_GROUP=batch
REWARD_STD=true
RELAX_STEPS=50
DEEP_STEPS=200
STAB_HI=3.0
W_STABILITY=1.0
W_META=2.0
W_STABLE=1.0
W_CREATIVITY=1.5
W_COMP_DIV=1.0
W_STRUCT_DIV=0.25
W_COMP_VALID=1.0
W_ELEMENT=0.0
ELEMENT_GATE=none

case "$RECIPE" in
  DNG-O06) ;;
  DNG-O07) ETA=0.25 ;;
  ALEX-C030)
    BASE_MODE=regular; BATCH=64; ETA=0.2; LR=1e-4; KL=0.001; KL_SKIP=10.0
    REFRESH=0; INNER=2; GRAD_STEPS=8; GRAD_STRATEGY=random; GRAD_CLIP=1.0
    LOGP=trajectory; ADV_GROUP=natoms; REWARD_STD=false; RELAX_STEPS=5; DEEP_STEPS=0
    STAB_HI=1.0; W_STABILITY=1.0; W_META=2.0; W_STABLE=0.0
    W_CREATIVITY=1.0; W_COMP_DIV=0.5; W_STRUCT_DIV=0.1; W_COMP_VALID=0.5
    ;;
  HYBRID-QD)
    W_ELEMENT=0.10
    ELEMENT_GATE=mix
    ;;
esac

if [[ "${SMOKE:-0}" == 1 ]]; then
  MAX_ITERS="${SMOKE_ITERS:-1}"
  REQUIRED_ITERS=("$MAX_ITERS")
  CKPT_ITERS="$MAX_ITERS"
  BATCH="${SMOKE_BATCH:-4}"
fi

print_config() {
  echo "[long4] run=$RUN gpu=$GPU base=$BASE mode=$BASE_MODE"
  echo "[long4] lr=$LR eta=$ETA kl=$KL refresh=$REFRESH batch=$BATCH"
  echo "[long4] minimum_image logp=$LOGP grouping=$ADV_GROUP inner=$INNER clip=$CLIP G=$GRAD_STEPS/$GRAD_STRATEGY"
  echo "[long4] reward_std=$REWARD_STD relax=${RELAX_STEPS}+${DEEP_STEPS} element=$W_ELEMENT/$ELEMENT_GATE"
  echo "[long4] checkpoints=${REQUIRED_ITERS[*]} MP20_reference no_global_anchor"
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then print_config; exit 0; fi

[[ -x "$PYTHON_BIN" ]] || { echo "[error] missing Python=$PYTHON_BIN" >&2; exit 2; }
[[ -n "$BASE" ]] || { echo "[error] set BASE to the SFT backbone checkpoint" >&2; exit 2; }
[[ -n "$DATA_ROOT" ]] || { echo "[error] set DATA_ROOT to the MP20 dataset directory" >&2; exit 2; }
[[ -n "$NEQUIP" ]] || { echo "[error] set NEQUIP to the compiled NequIP model glob" >&2; exit 2; }
[[ -n "$PPD" ]] || { echo "[error] set PPD to the MP2020 phase-diagram pickle" >&2; exit 2; }
[[ -s "$BASE" ]] || { echo "[error] missing base=$BASE" >&2; exit 2; }
[[ "$(sha256sum "$BASE" | awk '{print $1}')" == "$EXPECTED_BASE_SHA" ]] || {
  echo "[error] base checkpoint SHA mismatch" >&2; exit 3;
}
[[ -d "$DATA_ROOT/raw" ]] || { echo "[error] missing MP20 reference=$DATA_ROOT" >&2; exit 2; }
compgen -G "$NEQUIP" >/dev/null || { echo "[error] NEQUIP matched no files: $NEQUIP" >&2; exit 2; }
[[ -s "$PPD" ]] || { echo "[error] missing phase diagram=$PPD" >&2; exit 2; }
if [[ "$RECIPE" == HYBRID-QD ]]; then
  [[ -s "$INIT_SAMPLES" ]] || { echo "[error] missing Hybrid initializer=$INIT_SAMPLES" >&2; exit 2; }
  INIT_SAMPLES="$INIT_SAMPLES" "$PYTHON_BIN" - <<'PY'
import os, torch
x = torch.load(os.environ["INIT_SAMPLES"], map_location="cpu", weights_only=False)
assert isinstance(x, list) and len(x) == 2500, (type(x), len(x))
PY
fi

complete=1
for iteration in "${REQUIRED_ITERS[@]}"; do
  [[ -s "$OUT/checkpoints/iter_$(printf '%06d' "$iteration").pt" ]] || complete=0
done
if (( complete )) && [[ -s "$TRAIN_COMPLETE" ]]; then
  echo "[long4] already complete=$RUN"
  exit 0
fi

if [[ -d "$OUT" && ! -s "$STATE" ]]; then
  archive="$CAMPAIGN/runtime/archive/nonresumable/${RUN}_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$(dirname "$archive")"
  mv "$OUT" "$archive"
  echo "[long4] archived non-resumable output=$archive"
fi
RESUME_ARGS=()
if [[ -s "$STATE" ]]; then
  RESUME_ARGS=(--resume "$STATE")
  echo "[long4] resuming=$STATE"
fi
mkdir -p "$OUT/checkpoints" "$OUT/launch_attempts"

exec 9>"/tmp/fieldforge_alex_pt_sft_rl_gpu${GPU}.lock"
flock 9
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export FIELDFORGE_RELAX_PROGRESS_EVERY="${FIELDFORGE_RELAX_PROGRESS_EVERY:-1}"

SOURCE_SHA="$({
  find src/fieldforge -type f -name '*.py' -print0
  printf '%s\0' \
    scripts/rl/alex/reproduce_pt_sft_rl.sh \
    scripts/rl/alex/evaluate_pt_sft_rl.sh \
    scripts/rl/evaluation/strict625.py \
    configs/eval/strict625.yaml
} | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')"
if [[ -n "${EXPECTED_SOURCE_SHA:-}" && "$SOURCE_SHA" != "$EXPECTED_SOURCE_SHA" ]]; then
  echo "[error] source changed after campaign initialization" >&2; exit 21
fi

CONFIG="$OUT/RUN_CONFIG.tsv"
CONFIG_TMP="$CONFIG.expected.$$"
{
  printf 'key\tvalue\n'
  printf 'recipe\t%s\nseed\t%s\nbase_checkpoint\t%s\nbase_sha256\t%s\nbase_sample_mode\t%s\n' \
    "$RECIPE" "$SEED" "$BASE" "$EXPECTED_BASE_SHA" "$BASE_MODE"
  printf 'source_sha256\t%s\nreference\tmp20\nminimum_image\ttrue\nglobal_anchor\tfalse\n' "$SOURCE_SHA"
  printf 'batch\t%s\neta\t%s\nlr\t%s\nkl\t%s\nkl_skip\t%s\nrefresh\t%s\n' \
    "$BATCH" "$ETA" "$LR" "$KL" "$KL_SKIP" "$REFRESH"
  printf 'clip\t%s\ninner\t%s\ngrad_steps\t%s\ngrad_strategy\t%s\ngrad_clip\t%s\n' \
    "$CLIP" "$INNER" "$GRAD_STEPS" "$GRAD_STRATEGY" "$GRAD_CLIP"
  printf 'logp\t%s\ngrouping\t%s\nreward_standardize\t%s\nrelax_steps\t%s\ndeep_steps\t%s\n' \
    "$LOGP" "$ADV_GROUP" "$REWARD_STD" "$RELAX_STEPS" "$DEEP_STEPS"
  printf 'w_stability\t%s\nw_metastable\t%s\nw_stable\t%s\nw_creativity\t%s\n' \
    "$W_STABILITY" "$W_META" "$W_STABLE" "$W_CREATIVITY"
  printf 'w_comp_diversity\t%s\nw_struct_diversity\t%s\nw_comp_valid\t%s\n' \
    "$W_COMP_DIV" "$W_STRUCT_DIV" "$W_COMP_VALID"
  printf 'w_element_coverage\t%s\nelement_gate\t%s\nelement_init\t%s\n' \
    "$W_ELEMENT" "$ELEMENT_GATE" "$INIT_SAMPLES"
  printf 'max_iters\t%s\nckpt_iters\t%s\n' "$MAX_ITERS" "$CKPT_ITERS"
} > "$CONFIG_TMP"
if [[ -s "$CONFIG" ]]; then
  cmp -s "$CONFIG_TMP" "$CONFIG" || {
    rm -f "$CONFIG_TMP"; echo "[error] run config differs from resumable output=$CONFIG" >&2; exit 21;
  }
  rm -f "$CONFIG_TMP"
else
  mv "$CONFIG_TMP" "$CONFIG"
fi

ELEMENT_ARGS=()
if [[ "$RECIPE" == HYBRID-QD ]]; then
  ELEMENT_ARGS=(
    --w_element_coverage 0.10 --element_coverage_mode atom
    --element_coverage_ema_decay 0.90 --element_coverage_js_coef 1.0
    --element_coverage_top1_coef 0.0 --element_coverage_top4_coef 0.0
    --element_coverage_quality_gate mix --element_coverage_init_samples "$INIT_SAMPLES"
  )
else
  ELEMENT_ARGS=(--w_element_coverage 0.0)
fi

print_config
set +e
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_BIN" -m fieldforge.rl.train_rf_grpo \
  --base_ckpt "$BASE" --base_sample_mode "$BASE_MODE" --seed "$SEED" \
  --data_root "$DATA_ROOT" --dataset_name mp20 \
  --nequip_compile_path "$NEQUIP" --thermo_ppd "$PPD" --output_dir "$OUT" \
  --batch_size "$BATCH" --num_steps 50 --eta "$ETA" --eta_type "$ETA" --eta_frac "$ETA" --eta_lat "$ETA" \
  --lr "$LR" --outer_lr_schedule constant \
  --kl_coef "$KL" --kl_skip_threshold "$KL_SKIP" --ref_refresh_every "$REFRESH" \
  --global_anchor_ckpt "" --global_anchor_kl_coef 0.0 \
  --clip_eps "$CLIP" --inner_epochs "$INNER" --behavior_kl_target 0.0 \
  --grad_steps "$GRAD_STEPS" --grad_step_strategy "$GRAD_STRATEGY" \
  --grad_step_late_frac 0.5 --grad_clip "$GRAD_CLIP" --geometry_lr_scale 1.0 \
  --frac_logprob_mode minimum_image --logp_mode "$LOGP" --normalize_logp true \
  --advantage_grouping "$ADV_GROUP" --advantage_shrinkage_prior 8 \
  --reward_standardize "$REWARD_STD" --reward_backend standard \
  --reward_relax_steps "$RELAX_STEPS" --reward_relax_mode batch \
  --reward_relax_deep_steps "$DEEP_STEPS" --reward_relax_deep_cutoff 0.15 \
  --reward_min_dist 0.5 --reward_ehull_floor -0.5 \
  --reward_guard_min_volume 1e-3 --reward_guard_min_volume_per_atom 1e-3 \
  --reward_guard_min_singular_value 1e-3 --reward_guard_max_condition_number 1e6 \
  --reward_guard_min_normalized_gram_det 1e-8 \
  --reward_meta_tau_start 0.1 --reward_meta_tau_end 0.1 --reward_meta_tau_anneal_iters 0 \
  --reward_soft_meta_margin 0.2 --reward_stab_clip_hi "$STAB_HI" --reward_stab_clip_lo 0.0 \
  --reward_creativity_mode amd --reward_validity_mode smact \
  --comp_diversity_mode element_fraction --amd_k 100 \
  --w_stability "$W_STABILITY" --w_metastable "$W_META" --w_soft_metastable 0.0 \
  --w_msun_product 0.0 --w_stable "$W_STABLE" --w_creativity "$W_CREATIVITY" \
  --w_comp_diversity "$W_COMP_DIV" --w_struct_diversity "$W_STRUCT_DIV" \
  --w_comp_valid "$W_COMP_VALID" --ref_subsample 30000 \
  --max_iters "$MAX_ITERS" --ckpt_every 50 --ckpt_iters "$CKPT_ITERS" \
  --save_best_checkpoints false --save_training_state true --training_state_every 1 \
  --heartbeat_file "$OUT/heartbeat.json" \
  "${ELEMENT_ARGS[@]}" "${RESUME_ARGS[@]}" \
  2>&1 | tee -a "$OUT/train.log"
status="${PIPESTATUS[0]}"
set -e
(( status == 0 )) || exit "$status"

for iteration in "${REQUIRED_ITERS[@]}"; do
  checkpoint="$OUT/checkpoints/iter_$(printf '%06d' "$iteration").pt"
  [[ -s "$checkpoint" ]] || { echo "[error] missing checkpoint=$checkpoint" >&2; exit 4; }
done
[[ -s "$STATE" ]] || { echo "[error] missing final training state=$STATE" >&2; exit 4; }

OUT="$OUT" STATE="$STATE" MAX_ITERS="$MAX_ITERS" "$PYTHON_BIN" - <<'PY'
import json, os, torch
state = torch.load(os.environ["STATE"], map_location="cpu", weights_only=False)
expected = int(os.environ["MAX_ITERS"])
assert int(state.get("iter", -1)) == expected, (state.get("iter"), expected)
rows = [json.loads(x) for x in open(os.path.join(os.environ["OUT"], "diagnostics.jsonl")) if x.strip()]
assert [int(x["iter"]) for x in rows] == list(range(expected))
PY

tmp="$TRAIN_COMPLETE.tmp.$$"
printf 'recipe=%s\nseed=%s\nfinal_iter=%s\nsource_sha256=%s\nbase_sha256=%s\n' \
  "$RECIPE" "$SEED" "$MAX_ITERS" "$SOURCE_SHA" "$EXPECTED_BASE_SHA" > "$tmp"
mv "$tmp" "$TRAIN_COMPLETE"
echo "[long4] TRAIN_COMPLETE run=$RUN"
