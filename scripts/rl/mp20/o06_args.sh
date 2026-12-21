# Shared O06 hyperparameters for the frozen reproduction and new training runs.
RL_LR="8e-5"
RL_ETA_TYPE="0.15"
RL_ETA_FRAC="0.15"
RL_ETA_LAT="0.15"
RL_KL="5e-4"
RL_GRAD_STEPS="25"
RL_GRAD_CLIP="2.0"
RL_REF_REFRESH="5"
RL_GEOMETRY_LR_SCALE="1.0"
RL_MSUN_PRODUCT="0.0"

common_train_args=(
  --data_root "$DATA_ROOT" --dataset_name mp20
  --nequip_compile_path "$NEQUIP_COMPILE_PATH"
  --thermo_ppd "$THERMO_PPD"
  --batch_size 96 --num_steps 50 --frac_logprob_mode minimum_image --global_anchor_kl_coef 0
  --behavior_kl_target 0 --grad_step_strategy stratified --grad_step_late_frac 0.5
  --ckpt_every 10 --save_best_checkpoints false --deterministic false --repro_fingerprints false
  --save_training_state true --training_state_every 1 --logp_mode per_step --normalize_logp true
  --advantage_grouping batch --advantage_shrinkage_prior 8 --reward_standardize true
  --reward_creativity_mode amd --reward_validity_mode smact --reward_stab_clip_hi 3.0 --reward_stab_clip_lo 0.0
  --w_creativity 1.5 --w_comp_diversity 1.0 --comp_diversity_mode element_fraction --w_struct_diversity 0.25
  --w_soft_metastable 0.0 --w_near_hull_topk 0.0 --near_hull_topk_frac 0.2
  --w_stable_boundary 0.0 --stable_boundary_margin 0.05 --w_stable_cvar 0.0
  --stable_cvar_frac 0.35 --stable_cvar_margin 0.12 --reward_ehull_floor -0.5 --reward_min_dist 0.5
  --reward_guard_min_volume 1e-3 --reward_guard_min_volume_per_atom 1e-3 --reward_guard_min_singular_value 1e-3
  --reward_guard_max_condition_number 1e6 --reward_guard_min_normalized_gram_det 1e-8
  --reward_relax_steps 50 --reward_relax_mode batch --reward_relax_deep_steps 200 --reward_relax_deep_cutoff 0.15
  --reward_meta_tau_start 0.1 --reward_meta_tau_end 0.1 --reward_meta_tau_anneal_iters 0
  --reward_soft_meta_margin 0.2 --kl_skip_threshold 5.0 --ref_subsample 30000
)

o06_args=(
  --base_ckpt "$BASE_CHECKPOINT" --base_sample_mode ema --seed "$TRAIN_SEED"
  --eta "$RL_ETA_TYPE" --eta_type "$RL_ETA_TYPE" --eta_frac "$RL_ETA_FRAC" --eta_lat "$RL_ETA_LAT"
  --lr "$RL_LR" --kl_coef "$RL_KL" --clip_eps 0.03 --inner_epochs 1
  --grad_steps "$RL_GRAD_STEPS" --grad_clip "$RL_GRAD_CLIP" --geometry_lr_scale "$RL_GEOMETRY_LR_SCALE"
  --w_stability 1 --w_metastable 2 --w_stable 1 --w_comp_valid 1 --w_msun_product "$RL_MSUN_PRODUCT"
  --ref_refresh_every "$RL_REF_REFRESH" "${common_train_args[@]}"
)
