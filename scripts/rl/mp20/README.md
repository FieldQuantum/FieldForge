# O06 four-seed paper reproduction

This directory contains the MP20 production experiment. It
trains O06 directly from the EMA weights of the DNG-FF-25k SFT checkpoint,
selects one checkpoint per training seed with AA4 strict-625, and evaluates the
same selected checkpoint with AA0 strict-625.

## Direct launch

Set all external inputs explicitly:

```bash
export BASE_CHECKPOINT=/path/to/step_0025000.pt
export DATA_ROOT=/path/to/data/mp20
export NEQUIP_COMPILE_PATH='/path/to/mlip/nequip/*.nequip.pt2'
export THERMO_PPD=/path/to/data/mp20/hull/2023-02-07-ppd-mp.pkl
export LEM_ROOT=/path/to/lemat-genbench
export MACE_MODEL_CACHE=/path/to/offline/macempa0mediummodel
export ARTIFACT_ROOT=/path/to/writable/artifacts

BATCH_TAG=stability_rl_repro_r1 GPU_LIST=0,1,2,3 \
  bash scripts/rl/mp20/reproduce.sh
```

The launcher requires four distinct A100-80GB-class GPUs. Use
`PREPARE_ONLY=1` for a no-training preflight.

## Single-GPU FP32 training with a new SFT checkpoint

Use a trusted checkpoint containing EMA weights and the element codebook.
Install the RL dependencies with `uv sync --extra rl`. Set `DATA_ROOT` to
the full MP-20 dataset, and set `NEQUIP_COMPILE_PATH` and `THERMO_PPD`
as above. Choose a new output directory for each seed and execution mode.

```bash
export BASE_CHECKPOINT=/path/to/sft/checkpoints/step_0005000.pt
export OUTPUT_DIR=outputs/rl/fast_seed42
CUDA_VISIBLE_DEVICES=0 TRAIN_SEED=42 RL_MODE=fast \
  uv run --extra rl bash scripts/rl/mp20/train_fast.sh
```

The launcher runs one training seed and records the actual checkpoint SHA-256
in the run provenance. It uses the O06 batch of 96, 50 rollout steps, 25
stratified gradient steps and 40 iterations. Set `MAX_ITERS=3` for a short
check. Each iteration saves a resumable training state. To continue, keep
the same inputs, seed and mode, and set
`RESUME="$OUTPUT_DIR/checkpoints/training_state_latest.pt"`.
Use the regular policy for evaluation. Run strict-625 selection separately.

- `RL_MODE=conservative` shares per-step policy outputs between the likelihood
  and local KL losses. This requires zero dropout and a single local KL
  reference. Floating-point gradient accumulation order can change.
- `RL_MODE=fast` (default for this launcher) also compiles the Transformer
  blocks for sampling and updates and uses CUDA fused AdamW. Both modes keep
  FP32. Compilation adds startup time and can change numerical trajectories.

The corresponding trainer flags are `--reuse_policy_forward`,
`--compile_blocks` and `--fused_adamw`. All three are opt-in in the Python
trainer. The four-seed reproduction retains its fixed checkpoint hash,
hardware preflight and original training options.

## Matched SFT baseline at AA0 and AA4

With the same external variables, evaluate the unmodified SFT EMA checkpoint
using exactly the same strict-625 protocol at both AA0 and AA4 on one GPU:

```bash
BASELINE_TAG=sft_aa04_r1 GPU=0 \
  bash scripts/rl/mp20/evaluate_backbone.sh
```

This baseline wrapper is evaluation-only and never modifies the checkpoint.

## Transaction layout

Each training seed (`42`, `101`, `157`, `211`) has its own output, watchdog,
manifest, evaluation and selection directories. AA4 evaluates all four saved
iterations and selects the canonical checkpoint; AA0 evaluates only that bound
checkpoint. A candidate is complete only after the exact-625 signature and
cardinality checks pass. The final aggregate is written under:

```text
<ARTIFACT_ROOT>/mp20_o06_paper_reproduction_<BATCH_TAG>/summary/
```

An interrupted campaign is resumed by repeating the identical command with the
same tag. A changed configuration requires a new tag.
