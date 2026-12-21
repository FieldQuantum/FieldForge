# Reinforcement learning in FieldForge

FieldForge exposes one shared RL implementation for MP20 and Alex. Scientific
differences are configuration choices; benchmark names are not Python package
boundaries.

## Repository map

- `src/fieldforge/rl`: GRPO training on top of the `fieldforge.core` model, flow,
  data and thermodynamics code (no second copy of them);
- `configs/rl/methods`: reusable method definitions;
- `configs/eval/strict625.yaml`: the strict-625 local evaluation protocol, run by
  the core evaluator (`fieldforge eval`);
- `configs/rl/paper`: complete paper recipes and historical route records;
- `scripts/rl`: thin, restart-safe launch and evaluation entrypoints;
- `tests/test_reproduction.py`: the end-to-end reproduction check, whose RL case
  runs two GRPO iterations on a tiny model;
- `reproducibility/rl`: the reference strict-625 result read by the MP20 launcher
  (structure bundles and run manifests are not shipped).

Install the optional dependencies with `uv sync --extra rl --group dev`. The
only RL-specific entrypoint is `fieldforge-rl-train`; sampling and evaluation of
RL checkpoints use the core `fieldforge sample` / `fieldforge eval` commands
(RL iteration checkpoints carry no EMA weights, so pass `sample_mode=regular`).

The exact MP20 paper reproduction is documented in
`scripts/rl/mp20/README.md`. Alex provenance is documented in
`docs/rl/alex_provenance.md` and its launch interface in
`scripts/rl/alex/README.md`.

## Reproducibility boundary

Historical run aliases remain in the paper configs so old artifacts can be traced, but
public method descriptions use semantic route names and resolved
hyperparameters. Checkpoints and datasets are external inputs bound by SHA256;
generated run directories never belong under `reproducibility/rl`.
