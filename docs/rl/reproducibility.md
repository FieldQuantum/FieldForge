# Reproducibility and external assets

## Required scientific inputs

The following inputs are intentionally external to Git:

1. DNG-FF-25k SFT checkpoint
   `dng_FF_sft-qb-onhull00/checkpoints/step_0025000.pt`, SHA256
   `aa1d7695e18bdaa61ddbd5b0cc1d98e7b4835c5d486755d7169c4555c43d1fed`;
2. the MP20 dataset used by the training code;
3. the compiled NequIP potential used by the reward relaxation;
4. the MP2020-compatible phase-diagram pickle;
5. the MACE/LeMat-GenBench environment and offline MACE model required by the
   strict evaluator.

The launcher accepts their locations through `BASE_CHECKPOINT`, `DATA_ROOT`,
`NEQUIP_COMPILE_PATH`, `THERMO_PPD`, `LEM_ROOT` and `MACE_MODEL_CACHE`. The MACE
hull files default to their standard paths under `LEM_ROOT` and can be overridden
with `MACE_HULL_LOCAL` and `MACE_HULL_MATRIX_LOCAL`. No user-specific filesystem
path is part of the frozen method.

## Reproduction boundary

`uv.lock` freezes Python dependencies, while CUDA, GPU kernels and relaxation
branching are not bitwise deterministic. Correct reproduction therefore means:

- the same checkpoint hash and scientific configuration;
- successful protocol/cardinality/signature validation;
- a four-seed result statistically consistent with the frozen reference;
- not exact equality of every generated structure or metric.

The launcher creates a hashed source snapshot before work starts. Every training
seed owns separate training, evaluation, temporary, selection and completion
paths. Repeating the same tag resumes validated work; a concurrent duplicate tag
is rejected by a lock. Production reproduction also rejects a dirty Git checkout
so that `GIT_HEAD` and the source manifest identify the executable source.

## Preflight

Run the production command with `PREPARE_ONLY=1`. This checks GPU count and
memory, disk and inode headroom, checkpoint SHA256, checkpoint-loader
compatibility, required paths, source snapshot integrity and all four candidate
commands without starting training. It also deep-dry-runs both AA0 and AA4
strict-625 engine routes. The baseline entry supports the same `PREPARE_ONLY=1`
mode.
