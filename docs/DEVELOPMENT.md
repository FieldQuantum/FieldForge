# FieldForge Developer Guide

For people who modify the code: a command cheat sheet, the module breakdown, and the internal conventions around configs and evaluation protocols. To reproduce the experiments, read the [README](../README.md) first; this document adds the code structure and implementation details the README does not expand on.

## Environment

- Python 3.12, managed by `uv` (`pyproject.toml` pins PyTorch 2.8, CUDA 12.8 wheels on Linux).
- Setup: `uv python install 3.12 && uv sync` (add `--group dev` for `pytest`).
- Single CLI entrypoint: `fieldforge <command> -c <config.yaml>` (`pyproject.toml`'s `[project.scripts]`, backed by `src/fieldforge/core/_cli.py::main`). Use `fieldforge ...` inside the venv or `uv run fieldforge ...`; there are no more standalone `src/*.py` scripts to invoke directly.
- Datasets live under `data/<dataset_name>/`; fetch with `fieldforge download --datasets all` (available: `mp20`, `alex_mp20`, `mpts_52`).
- Thermo stability evaluation needs the MP phase-diagram pickle `2023-02-07-ppd-mp.pkl` at `data/mp20/hull/` — get it from Matbench Discovery v1.0.0 on Figshare (article 22715158, file 40344436); it is NOT covered by `fieldforge download`. The NequIP backend additionally needs a compiled `.nequip.pt2` (see README section 3, "Thermo stability backends").

## Common commands

All four workflows (train / eval / sample / table) go through the same `fieldforge` entrypoint, config-first: `fieldforge <command> -c <config.yaml> [--ckpt <path>] [--set key=value ...]`. `--set` values are YAML-parsed (keeps type); **if the key already lives under a group in the yaml, you must use the dotted path** (`--set sampling.sample_frequency=999`) — a bare key collides with the grouped one and `fieldforge` exits with `ValueError: config key '...' appears in two places (...)` (see README section 4, "Metric definitions and key conventions", item 9). Use `fieldforge resolve -c <config.yaml>` to print the fully-merged config without running anything.

Training (multi-GPU auto-launches via torchrun when the config's `launcher.nproc_per_node > 1` — `configs/train/dng.yaml` is the canonical DNG recipe, `configs/train/csp_mp20.yaml` / `csp_mpts.yaml` the canonical CSP ones):

```bash
fieldforge train -c configs/train/dng.yaml                    # auto-resumes from the latest step_*.pt
fieldforge train -c configs/train/dng.yaml --set resume=none  # force training from scratch
fieldforge train -c configs/train/csp_mp20.yaml        # CSP on MP-20
fieldforge train -c configs/train/csp_mpts.yaml        # CSP on MPTS-52
fieldforge train -c configs/train/sft_dng.yaml                # SFT: weights-only warm start from the DNG base (init_from), on-hull 5k subset
```

SFT subsets are built with `python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv --mode low_hull --target-size 5000 --dataset-root data/mp20_sft_lowhull` (ported from an internal subset builder that is not shipped here; `--ids-file configs/sft/*.txt` reproduces the exact reported subsets). SFT uses `init_from` (weights + EMA only, fresh optimizer, step 0) — never `resume` (full restore; the two are mutually exclusive). When training on a filtered subset keep `metrics_data_root: data/mp20` so novelty/UN/MSUN references stay the full corpus; the value is stored in `model_args` and inherited by eval. See README "SFT post-training".

CSP training uses the same entrypoint; `--csp` (atom types fixed from the target, type-loss path zeroed, CSP-specific selectors/metrics activate) is set via `csp: true` in `configs/train/csp_mp20.yaml` / `csp_mpts.yaml` rather than passed on the command line.

DNG checkpoint evaluation — `configs/eval/dng.yaml` pins the protocol (sample count, seed, `rf_num_steps`, thermo backend, hull version); output location is `--set report_dir=...` (DNG-only flag name, **not** `--output_dir`):

```bash
fieldforge eval -c configs/eval/dng.yaml --ckpt <ckpt> --set report_dir=outputs/eval_dng/<run>
```

**Fast eval** (validity / unique / novel / UN / wdist only — skips the slow NequIP relaxation, runs in minutes): use `configs/eval/dng_fast.yaml`, or add `--set thermo_count=0` to any DNG eval config.

CSP checkpoint evaluation — output location is `--set output_dir=...` (**not** `--report_dir`; DNG and CSP eval use two different, non-interchangeable flag names — see Global Constraint 10 in `_cli.py`):

```bash
fieldforge eval -c configs/eval/csp_mp20.yaml --ckpt <ckpt> --set output_dir=outputs/eval_csp/<run>
fieldforge eval -c configs/eval/csp_mpts.yaml --ckpt <ckpt> --set output_dir=outputs/eval_csp/<run>
```

`--index_start` / `--limit` (set via `--set`) shard a big test split across GPUs; merge the shards afterwards with `python -m fieldforge.core.scripts.merge_csp_shards` (match_rate is weighted by question count, RMS by matched count — the two differ, and merging them wrong silently biases the number).

LeMat-Bench submission structures (N-seed slicing, `configs/eval/lematbench.yaml`; `num_samples`/`thermo_count` in that config are **totals**, divided by `len(seeds)` at runtime — a non-divisible total prints a warning and truncates, it does not error):

```bash
fieldforge eval -c configs/eval/lematbench.yaml --ckpt <ckpt> --set report_dir=outputs/eval_dng/<run>_lemat
python -m fieldforge.core.scripts.aggregate_10seed_lemat --report_dir outputs/eval_dng/<run>_lemat
```

Offline sampling only (no eval stack):

```bash
fieldforge sample -c configs/eval/dng.yaml --ckpt <ckpt> \
  --set output_dir=<dir> --set num_samples=256          # writes samples.pt / samples.xyz / summary.json
```

Viewing eval results: use `fieldforge table` rather than grepping logs. It parses every `metrics.json` under a report dir into one metrics table (DNG output only — CSP's `csp_eval_<split>.json` is small enough to read directly):

```bash
fieldforge table outputs/eval_dng/<run>
# also accepts individual metrics.json paths, globs, and --format {plain,markdown,csv}
```

Tests: `uv run pytest tests/ -q` — a single file, `tests/test_reproduction.py`, that drives every user-facing entrypoint (SFT subset builder, PT → SFT, CSP, `eval`, `sample`, GRPO RL) on a tiny synthetic MP-20 set on CPU. It is deliberately the only test: it checks what a user reproduces, not internals.

Lint: `ruff.toml` defines the full rule set (`select = ["E", "F", "I", "UP", "B"]`), but CI (`.github/workflows/ci.yml`) only enforces the F subset (pyflakes — unused imports/names, undefined names) via `ruff check --select F src/ tests/`; run that same command locally (`uv run ruff check --select F src/ tests/`) to reproduce the CI gate. E/I/UP/B are pre-existing style debt (import ordering, `zip(...)` missing `strict=`, bare `except`, deprecated typing spellings — ~84 hits today via `ruff check src/ tests/` with no `--select`) that are left as-is on purpose; a repo-wide style pass is out of scope for now.

## Architecture

Training uses a single objective — Rectified Flow — through one entrypoint (`fieldforge train`, backed by `src/fieldforge/core/components/train.py`). Two workflows are gated by `--csp` (set via `csp: true` in a training config, not passed on the command line):

- **DNG** (default, `configs/train/dng.yaml`): predicts atom types + fractional coords + lattice; evaluated with validity / Wasserstein / novelty / SUN.
- **CSP** (`configs/train/csp_mp20.yaml` for MP-20, `configs/train/csp_mpts.yaml` for MPTS-52, both `csp: true`): atom types fixed from target; type-loss path zeroed; evaluated with match rate / RMS at top-k.

### Model stack (`src/fieldforge/core/models/fieldforge`)

`FieldForgeModel` (`model.py`) is a transformer trunk (`trunk.py::TransformerTrunk`) over tokenized crystals:
- per-token features = continuous type embedding (`type_encoding.py`) + Fourier coord embedding (or coordinate 3D-RoPE via `--coord_pos_mode rope`) + a global lattice embedding (`embeddings.py::LatticeEmbedder`),
- optional **GEM (Geometry Enhancement Module)** (`gem.py::GeometryEnhancementModule`) attention bias from pairwise distances (`--use_distance_bias`) and/or edge RBFs (`--use_edge_bias`, `--edge_bias_*`); `--pbc_radius` controls periodic image expansion for the bias,
- `heads.py::CrystalHeads` produces type / coord / lattice predictions via per-token linear heads (direct frac prediction).

One sampler in `src/fieldforge/core/modules/sampler.py`: `flow_sampler`, controlled by `--rf_num_steps`, `--rf_time_map`, `--rf_t_dist`, `--rf_t_mu`, `--rf_t_sigma`, `--rf_whiten`, `--rf_frac_path`, training-time noise `--rf_train_noise_{type,frac,lat}`, and stochastic-interpolant injection `--rf_stochastic_{eta_*,t_min,t_max}`. The `rf_*` CLI flag names are kept stable on purpose — they are the checkpoint ABI (`ckpt['model_args']` keys) — even though the underlying Python symbols were renamed (see below).

**Noise convention (important, do not violate)**: noise is added only during **training** (`--rf_train_noise_*`); **no noise is injected at generation/sampling time** (deterministic, `--rf_stochastic_eta_*=0`). Injecting noise at generation time blurs the geometry and drops validity.

`src/fieldforge/core/modules/flow.py` owns the RF-specific math: `sample_t`, `flow_interpolate`, `flow_forward`, `compute_flow_loss`, `apply_flow_whiten` / `undo_flow_whiten` (per-channel whitening on lattice / type), `flow_torus_frac_interpolate` + `wrap_frac_delta` + `zero_mean_frac` (torus-aware frac path), and `flow_time_to_gem_sigma` (maps RF flow-time, **not** logit-time, into the GEM noise gate — `--rf_time_map logit` only reshapes the time fed to `TimeEmbedder`; feeding that logit-mapped t into the noise gate instead would silently shift the gate's schedule). These were renamed from the old `rf_*` prefix during the layout refactor; only the CLI flags kept the `rf_*` name.

### Data (`src/fieldforge/core/datasets`)

`MP20Tokens` (`mp20_tokens.py`) is the canonical dataset. Each item is a **dict** with keys:

| key | shape | meaning |
| --- | --- | --- |
| `mp_id` | str | source material id |
| `A0` | `(NMAX,)` | atom types, padded with 0 |
| `F1` | `(NMAX, 3)` | fractional coords |
| `Y1` | `(6,)` | 6-d lattice representation |
| `pad_mask` | `(NMAX,)` | True at padding positions |
| `num_atoms` | int | real atom count |

`lattice_repr.py` converts between `Y1` and a latent form (`y1_to_lattice_latent` / `lattice_latent_to_y1`). `--nmax` (max atoms per cell) defaults from `DATASET_NMAX_DEFAULTS` keyed on `--dataset_name`.

Atom-type encoding (`src/fieldforge/core/models/fieldforge/type_encoding.py`, `--type_encoding`):
- `atomic_number` — one-hot-ish channel encoding (**argparse default**),
- `subatomic_tokenizer_raw` — raw 34-d descriptor,
- `subatomic_tokenizer_pca`, `_pca_8`, `_pca_16`, `_pca_24` — PCA-compressed variants.

**Important**: the DNG main line (`configs/train/dng.yaml`) trains with `subatomic_tokenizer_pca_16` (type_dim=16), **not the argparse default `atomic_number`**; the two CSP main lines (`configs/train/csp_mp20.yaml` / `csp_mpts.yaml`) do use `atomic_number`. Before diagnosing or reusing a ckpt you **must** read its top-level `ckpt['type_encoding']` field to verify the encoding instead of assuming the default -- otherwise you would apply the one-hot argmax decode to a PCA model (argmax lands on light elements everywhere and comp_valid collapses spuriously). A PCA model decodes by cosine nearest-neighbor snapping (`_decode_from_snap_table`), not by argmax.

Changing `--type_encoding` changes embedding dimensionality, so **resuming a checkpoint across encodings is invalid** — retrain from scratch.

### Training loop & config

`src/fieldforge/core/_config.py::build_parser` is the single source of truth for CLI flags (data, model, RF objective, sampling, EMA, checkpoint policy, thermo, CSP) — this is the parser `fieldforge train` dispatches to after flattening a config; `fieldforge resolve -c <config.yaml>` prints the merged config before that flattening. Read `build_parser` before adding or guessing flag semantics. Notable cross-cutting flags:
- `--best_ckpt_selector {auto, legacy, dng_*, csp_*}` — must be CSP-compatible iff `--csp` is set (`_config.py::validate_args` enforces this).
- `--loss_weights` is positional `[type, frac, lat]`.
- `--skip_nonfinite_step true` is the standard guard used in RF runs.

EMA tracking is in `src/fieldforge/core/common/ema.py`; checkpoint-selection logic (best/final/step_latest/epoch_latest) lives in `src/fieldforge/core/common/checkpoint.py`, the actual files are written by `components/train.py`. (No separate Muon optimizer module in this layout — `components/train.py` builds a plain `torch.optim.AdamW`.)

### Evaluation (`src/fieldforge/core/components`, `src/fieldforge/core/metrics`, `src/fieldforge/core/calculate`)

- `components/runtime.py` orchestrates per-step sampling batches (`SamplingContext`, `SamplingRequest`, `generate_sampling_batch`, `evaluate_dng_sampling_batch`, `evaluate_csp_sampling_batch`). Both train-time sampling and standalone checkpoint eval (`components/eval_dng.py`, `components/eval_csp.py`) go through this.
- `metrics/dng.py`, `metrics/csp.py`, `metrics/wasserstein.py`, `metrics/uniqueness_novelty.py`, `metrics/crystal.py`, `metrics/structure_stats.py` — metric implementations.
- `calculate/hull.py` (phase-diagram / e-above-hull math + `StabilityLogger`), `calculate/relax.py` (relaxation orchestration), `calculate/nequip.py` (NequIP backend) — CHGNet (default) or NequIP thermo relaxation. NequIP needs `--thermo_mlip nequip --nequip_compile_path <glob>`; `--nequip_relax_mode {sequential, batch}` selects the matching AOT artifact (`--target ase` vs `--target batch`).

**DNG evaluation defaults to `rf_aa_coords: 4` (anti-annealing on); CSP defaults to 0**: `configs/eval/{dng,dng_fast,lematbench}.yaml` all set 4; this is the reported-numbers protocol, not a neutral default. aa4 relative to aa0: MSUN +0.05 / valid +0.024 / E-hull −0.026, but novel −0.054 / U.N. −0.060 and wdist worse across the board (element frequency 0.64→1.12). The evidence is a consistent trend over 13 ckpts across two independent training runs. For an aa0 control use `--set rf_aa_coords=0` (change run_name too, otherwise it overwrites). The SUN/MSUN table and the wdist table must use the same aa. `configs/eval/csp_{mp20,mpts}.yaml` deliberately stay at 0 -- on CSP the optimal aa drifts among 4/6/8/12 depending on the recipe; it is a hyperparameter re-swept per ckpt.

**SUN / MSUN metric definition (the only one)**: relaxation pool = the first `--thermo_count` constructible structures; `eval/thermo_{stable,metastable}_rate` = the **overall rate** over the relaxed set; for `SUN`/`MSUN`, **U/N are recomputed separately on the post-relaxation pool** (in-pool dedup + novelty against the training set), = number satisfying S∧U∧N simultaneously ÷ total relaxed (failed relaxations count as unstable in the denominator). Diagnostic keys live under `eval_relaxed_pool/*`. Top-level `unique/novel/un_rate` remain full-batch **generation-side** metrics and are not mixed with the in-pool U/N definition. To confirm: check `meta.sun_definition == relaxed_pool_intersection` in `metrics.json`.

The training-time evaluation (`metrics/dng.py::compute_sun_metrics`) is a generation-side conditional decomposition of UN (a cheap proxy); it differs from this definition but moves in the same direction.

⚠ The old marginal-product definition (`metastable_rate × un_rate`) has been **removed from the code entirely** (the former `marginal_product/*` and `pool_MSUN_DEPRECATED_product` keys are no longer produced). It assumed stability and U∧N to be independent, whereas they are measurably negatively correlated (the more stable, the more likely it is already in MP), systematically inflating MSUN by about +0.05 and SUN by about +0.02. If an old `metrics.json` still contains those two keys, they must not be compared in magnitude against the intersection definition.

### Outputs layout

`--output_dir` (training) gets `checkpoints/{best,final,step_latest,epoch_latest,step_*}.pt` and `samples/<tag>_step_<step>/...`. DNG checkpoint eval writes `<report_dir>/<run_name>/metrics.json` (run_name defaults to `eval_<timestamp>` when not set) plus optional `samples.pt` / `sun_samples/` when the corresponding flags are set; CSP checkpoint eval writes `<output_dir>/csp_eval_<split>.json` directly (no run_name subdirectory).

### RL post-training (`src/fieldforge/rl`)

GRPO post-training is a sub-package of the `fieldforge` package and contains only the RL-specific
logic (SDE sampling + per-step log-prob, loss, rewards, online ckpt selection, reproduction
utilities); the model, flow, data, type encoding and thermodynamics are all imported directly
from `fieldforge.core`, and **no copy of core is allowed to reappear**. Capabilities that core
lacks are added to core (e.g. the `FIELDFORGE_RELAX_PROGRESS_EVERY` batch-relaxation progress
printing), not re-implemented on the RL side.

- The only entrypoint is `fieldforge-rl-train` (`fieldforge.rl.train_rf_grpo`), with its own
  argparse; it does not go through `configs/*.yaml + --set`. Sampling/evaluation of RL
  checkpoints uses core's `fieldforge sample / eval` (iteration ckpts store no EMA,
  `--set sample_mode=regular`).
- Paper reproduction goes through `scripts/rl/` (MP20 / Alex launchers, campaign runner,
  strict-625 evaluation engine). This is the one exception to the repository's rule against
  "recipe shell scripts": what they do is multi-GPU transactions, resume-from-checkpoint and
  signature verification, not the training recipe itself; the local evaluation segment of
  strict-625 is simply `fieldforge eval -c configs/eval/strict625.yaml`.
- The loader `rl/grpo/checkpoint_loader.py` delegates to `core.common.checkpoint`; when it meets
  a structural branch that core has already deleted (EDM, ltri, GEM type-pair / cart-fourier,
  non-direct coordinate heads) it raises immediately instead of silently degrading.
- Tests: only `tests/test_reproduction.py`, which runs each of the PT / SFT / CSP / eval /
  sample / RL entrypoints once (RL uses stubs in place of NequIP and AMD, so it runs without
  installing `--extra rl`); run it first when changing an entrypoint.

## Repository conventions

- `configs/train/{dng,csp_mp20,csp_mpts,sft_dng}.yaml` and `configs/eval/{dng,dng_fast,csp_mp20,csp_mpts,lematbench}.yaml` are the canonical, working invocation references (each layered on `configs/base.yaml`) — when adding a variant, prefer cloning the nearest existing config and updating its header comment to describe the actual diff.
- `fieldforge` sub-commands return real exit codes now — no more `python ... | tee` pipe masking a crash as "success" (the old failure mode: `bash cmd | tee file`'s `$?` reflects `tee`, which is always 0). `metrics.json` on disk is still the strongest signal an eval actually finished, but a nonzero exit code is trustworthy again too.
- **LeMat-Bench submissions must be sampled from the full batch**, never pre-filtered from the UN subset (pre-filtering novel+unique is biased).
- Generation/training writes a lot under `outputs/`, `wandb/`, and `data/`; all are gitignored.
- The historical single-purpose recipe shell scripts are not shipped; the `configs/*.yaml` + `fieldforge` CLI above replace them and are the authoritative form of every recipe. Comments that say "historical training scripts" refer to those; there is nothing to look up. The one exception is `scripts/rl/` (multi-GPU campaign / strict-625 evaluation transactions for the RL paper routes) — see the RL section above.
