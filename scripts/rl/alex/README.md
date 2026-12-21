# Alex RL paper routes

Alex uses the same `fieldforge.rl` implementation and evaluator as MP20. This
directory contains only thin launch adapters for the two manuscript routes.

## Historical PT to RL route

```bash
export RAW_BASE=/path/to/pt_checkpoint.pt
export RESCUE_BASE=/path/to/selected_stage1_checkpoint.pt  # Stage-2 recipes only
export DATA_ROOT=/path/to/data/mp20
export NEQUIP='/path/to/mlip/nequip/*.nequip.pt2'
export PPD=/path/to/mp20/hull/2023-02-07-ppd-mp.pkl

bash scripts/rl/alex/reproduce_pt_rl.sh S1-C015 3 0
```

The paper recipe is in `configs/rl/paper/alex_pt_rl.yaml`. The original run
manifest is archived separately. See [checkpoint provenance](../../../docs/rl/alex_provenance.md).

## PT to SFT to RL route

```bash
export BASE=/path/to/alex_sft_checkpoint.pt
export DATA_ROOT=/path/to/data/mp20
export NEQUIP='/path/to/mlip/nequip/*.nequip.pt2'
export PPD=/path/to/mp20/hull/2023-02-07-ppd-mp.pkl

bash scripts/rl/alex/reproduce_pt_sft_rl.sh DNG-O07 2 0
```

The semantic recipe is `configs/rl/paper/alex_pt_sft_rl.yaml`. Both launchers
write to `artifacts/` under the repository root by default, validate external
inputs before training, save resumable state every iteration and refuse to
reuse a run whose recorded configuration differs.

For a frozen paper checkpoint, run `evaluate_pt_rl.sh` or
`evaluate_pt_sft_rl.sh` with `CKPT`, `GPU_LIST` and the strict-625 evaluator
environment documented in `scripts/rl/evaluation/README.md`.
