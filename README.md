# FieldForge

**English** · [简体中文](README.zh-CN.md) · [Paper](https://arxiv.org/abs/2612.26436) · [Hugging Face](https://huggingface.co/FieldQuantum/FieldForge)

A Rectified-Flow transformer for de novo crystal generation (DNG) and crystal structure
prediction (CSP). There is a single command-line entry point, `fieldforge`; training,
evaluation and sampling all go through the same config-driven pipeline, and the `--csp`
semantics are driven by `csp: true` in the config rather than by two separate code bases.

**Code credits**

- **Jiahao Pi** developed the original FieldForge codebase.
- **Yijun Li** contributed the GRPO training code and reproduction scripts.
- **Caiyuan Ye** prepared the public release and verified the inference checkpoints.

Start with the CPU sampling example in [Quick start](#quick-start). For training and
evaluation, follow sections 1–3. Check the metric definitions in section 4 before
comparing results. The final sections cover testing and reproducing the RL experiments.

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for the code layout, module responsibilities
and development conventions.

---

## Contents

- [Environment setup](#environment-setup)
- [Data](#data)
- [Quick start](#quick-start)
- [1. Training](#1-training)
- [2. Evaluation](#2-evaluation)
- [3. Thermo stability backends](#3-thermo-stability-backends)
- [4. Metric definitions and key conventions (read before comparing numbers)](#4-metric-definitions-and-key-conventions-read-before-comparing-numbers)
- [5. Output directory layout](#5-output-directory-layout)
- [Tests](#tests)
- [RL paper reproduction](#rl-paper-reproduction)
- [Citation](#citation)

---

## Environment setup

Python 3.12, managed with `uv` (`pyproject.toml` pins PyTorch 2.8 / CUDA 12.8):

```bash
git clone https://github.com/FieldQuantum/FieldForge.git
cd FieldForge
uv python install 3.12
uv sync --frozen
source .venv/bin/activate
```

After installation, `fieldforge` is `.venv/bin/fieldforge` (from `[project.scripts]` in
`pyproject.toml`). For the commands below, use either form: `fieldforge ...` (after
activating the venv) or `uv run fieldforge ...`.

## Data

Data lives under `data/<dataset_name>/`:

```bash
fieldforge download --datasets all          # or any subset of mp20 / alex_mp20 / mpts_52
```

`--datasets` defaults to `all`. **The data is fetched from its original sources; this project
neither mirrors nor redistributes it** (`src/fieldforge/core/datasets/download.py`; see NOTICE
for copyright):

| Dataset | Source | Notes |
| --- | --- | --- |
| `mp20` | [chaitjo/MP20_ADiT](https://huggingface.co/datasets/chaitjo/MP20_ADiT) | Takes `raw/all.csv`, then `split_mp20.py` splits it locally into 27138/9046/9045 (row-for-row identical to the standard split) |
| `mpts_52` | [DiffCSP](https://github.com/jiaor17/DiffCSP/tree/main/data/mpts_52) | Three pre-split CSVs, usable as is |
| `alex_mp20` | [OMatG/Alex-MP-20](https://huggingface.co/datasets/OMatG/Alex-MP-20) | The source is parquet; the `cif` column is rebuilt locally with pymatgen from `cell`+`positions`+`atomic_numbers` (about 8 minutes, 1500 struct/s). None of the configs shipped with the repo use it |

In the dataset class `MP20Tokens` (`src/fieldforge/core/datasets/mp20_tokens.py`), each
sample is a dict with fields such as `A0` (atom types, padded with 0) / `F1` (fractional
coordinates) / `Y1` (6-dimensional lattice representation) / `pad_mask` / `num_atoms`;
`--nmax` (maximum atoms per cell) takes its default from `dataset_name` (mp20/alex_mp20=20,
mpts_52=52).

## Quick start

After setup, place a trusted copy of `FieldForge-MP20-PT.pt` in the repository root and generate two crystals.

```bash
fieldforge sample -c configs/eval/dng.yaml --ckpt FieldForge-MP20-PT.pt \
  --set sample_mode=regular --set num_samples=2 --set save_cifs=true \
  --set device=cpu --set output_dir=outputs/sample/quickstart
```

Find the CIF files in `outputs/sample/quickstart/cifs/`. This CPU example needs no training, phase diagram or compiled NequIP model. Run `fieldforge --help` to list the six subcommands. Each accepts `--help`.

Warnings about skipped evaluation keys are expected. `sample` reads the RF step count from the checkpoint and ignores `rf_aa_coords` in the evaluation YAML. Use `fieldforge eval` for AA4 evaluation.

For `eval` and `sample`, use `--ckpt PATH` for a trusted local checkpoint or
`--model PATH_IN_REPO` for a trusted `.pt` file in
[FieldQuantum/FieldForge](https://huggingface.co/FieldQuantum/FieldForge).
Use the exact relative path shown in the repository's file list. Hub access
requires permission to read the file. Downloads are cached locally.
If both options are supplied, `--ckpt` takes precedence.

Use `--set sample_mode=regular` for all six DNG checkpoints.

| Model alias | Hugging Face file |
| --- | --- |
| `ff-dng-mp20` | `FieldForge-MP20-PT.pt` |
| `ff-dng-mp20-sft` | `FieldForge-MP20-PT-SFT.pt` |
| `ff-dng-mp20-sft-rl` | `FieldForge-MP20-PT-SFT-RL.pt` |
| `ff-dng-alex-mp20` | `FieldForge-AlexMP20-PT.pt` |
| `ff-dng-alex-mp20-sft` | `FieldForge-AlexMP20-PT-SFT.pt` |
| `ff-dng-alex-mp20-sft-rl` | `FieldForge-AlexMP20-PT-SFT-RL.pt` |

These six files contain inference weights only. RL recipes that require a separate EMA state need the original training checkpoint.

The released Alex-MP-20 RL checkpoint differs from the one evaluated in the paper.

## 1. Training

Download the corresponding dataset and choose one command. DNG and MPTS-52 CSP default to two GPUs. MP-20 CSP defaults to four. Append `--set no_wandb=true` to disable Weights & Biases.

```bash
fieldforge train -c configs/train/dng.yaml
fieldforge train -c configs/train/csp_mp20.yaml
fieldforge train -c configs/train/csp_mpts.yaml
```

Both main-line configs use `_base_: ../base.yaml`: the flags shared by the DNG and CSP
main lines (GEM, coordinate 3D-RoPE, the RF objective, training-time path noise injection,
EMA, sandwich-norm, etc.) are centralized in `configs/base.yaml`; the per-line differences
(`type_encoding`, `d_model`, `batch_size`, `best_ckpt_selector`, etc.) are overridden in
`configs/train/{dng,csp_mp20,csp_mpts}.yaml`. Each configuration can be
expanded with `fieldforge resolve` into the final flattened JSON without actually training:

```bash
fieldforge resolve -c configs/train/dng.yaml
```

**auto-resume**: the top-level `resume` field in the config is tri-state (when omitted or
`auto`, it automatically finds the `step_*.pt` with the largest step count under
`<output_dir>/checkpoints/` and resumes from it; `none` forces a start from scratch; any
other string is treated as an explicit ckpt path). Neither main-line config hard-codes
`resume` (it is a run-time choice, not part of the recipe), so:

```bash
fieldforge train -c configs/train/dng.yaml                    # resumes if a ckpt exists, otherwise starts from scratch
fieldforge train -c configs/train/dng.yaml --set resume=none  # force training from scratch
```

**`--set key=value` overrides the config**: values are parsed with YAML syntax (types are
preserved). ⚠ **If the key already exists under some group, you must use the dotted path**
(e.g. `--set sampling.sample_frequency=999`), not the bare key name
(`--set sample_frequency=999`)—when the config is flattened into flags, **group names do not
become part of the flag name**, so a bare key name adds a new key with the same name at the
top level, and the flattening stage exits with an error as soon as it sees "the same key
appears in two groups":

```
ValueError: config key 'sample_frequency' appears in two places (sampling and <top level>);
group names are not part of the flag name, so same-named keys across groups would overwrite each other -- rename or merge them
```

(This is a known rough edge in the UX, not a bug—group names are purely an organizational
structure for human readers and play no part in flag parsing, so overriding an
already-grouped key with a bare key requires giving the group prefix explicitly.)

**Multi-GPU**: when `launcher.nproc_per_node > 1` in the config, `fieldforge train`
automatically `exec`s itself as
`torchrun --nproc_per_node=<N> --master_port=<configured, or derived from run_name>`, so there
is no need to assemble a torchrun command by hand;
`configs/train/{dng,csp_mp20,csp_mpts}.yaml` each come with their own `launcher:` section
already configured.

### Reproducing the two-GPU training runs

Use `configs/train/dng.yaml` for pretraining and `configs/train/sft_dng.yaml`
for fine-tuning. Both launch two processes with 64 structures per GPU
(128 total). The SFT recipe starts from the 1,500,000-step DNG checkpoint.

| Recipe | Peak learning rate | Warmup steps | Total steps | Validation interval | Checkpoint interval |
|---|---:|---:|---:|---:|---:|
| DNG | 2e-4 | 2,000 | 2,500,000 | 500 | 50,000 |
| SFT | 3e-5 | 1,000 | 50,000 | 500 | 5,000 |

Keep `max_steps` at the recipe value when timing the start of a run.
It determines the learning-rate schedule and caps the warmup length.
DDP synchronizes fixed geometry and embedding buffers at startup. Gradients
are reduced in FP32 even with BF16 autocast. All ranks agree on whether to
skip a non-finite update before changing the optimizer, scheduler or EMA.

### Checkpoint selection and disk writes

Both DNG pretraining recipes keep the lowest validation loss in `best.pt`
until the first finite MSUN score is available. From then on, only a higher
MSUN replaces it. With thermodynamic checks disabled, validation loss remains
the selection metric. Check `best_meta.json` for the selected step and metric.
Resuming in the same checkpoint directory restores this record. Starting
fresh or warm-starting from a donor starts a new selection history.
Use `final.pt` to evaluate the last training step, or a numbered checkpoint
to evaluate a specific step.

DNG pretraining enables `checkpoint.async_ckpt` for both `best.pt` and periodic
snapshots. Rank 0 serializes the state before training continues, then writes
the archive in the background. This takes about 1.1 GB of additional host
memory for the standard model. At most one write is pending. The next save
and the final checkpoint wait for it to finish. Use
`--set checkpoint.async_ckpt=false` for synchronous writes. Validation,
sampling and periodic checkpoint intervals stay the same in both modes.

Use `--set 'checkpoint.extra_ckpt_steps=[2219000]'` to retain additional
numbered checkpoints at specific optimizer steps. The periodic schedule
continues unchanged. Auto-resume includes these extra numbered checkpoints.

For a fresh run with a previous element table, set
`--set checkpoint.initial_codebook=/path/to/table.pt`. The file must contain
a single FP32 tensor saved with `torch.save`, in the same row order as
`element_codebook`. This initializes only the table. Resume and warm start
read the table from their source checkpoint.

### Optional faster DNG training on CUDA

`configs/train/dng_fast.yaml` inherits the DNG recipe and enables two optional
optimizations. It compiles the repeated Transformer blocks with `torch.compile`
and uses fused AdamW. The default two-GPU configuration uses 64 structures per
GPU. For a single GPU, set the batch size to 128 to keep the global batch fixed.

```bash
# Two GPUs
fieldforge train -c configs/train/dng_fast.yaml

# One GPU, separate output directory to keep auto-resume local to this run
fieldforge train -c configs/train/dng_fast.yaml \
    --set launcher.nproc_per_node=1 --set optim.batch_size=128 \
    --set output_dir=outputs/train_dng/dng_FF_fast_single
```

The first training step pays the compilation cost. Validation and sampling run
eagerly. Both recipes use the same checkpoint keys and element codebook format.
Compilation and fused AdamW can change floating-point rounding. Use `dng.yaml`
for the original optimizer and eager execution. Keep GPU count, optimizer and
compilation settings consistent when resuming or comparing runs.

For SFT, use `fieldforge train -c configs/train/sft_dng_fast.yaml`. It inherits
the same donor checkpoint and data paths as `sft_dng.yaml` and writes to a
separate directory. Block compilation and whole-model `optim.compile` are
mutually exclusive.

All training recipes reuse data workers across epochs when `data.num_workers`
is positive. Workers are reseeded each epoch to preserve the original shuffle
and augmentation streams. Use `--set data.num_workers=0` to load batches in
the main process.

### Optional faster MP-20 CSP training on CUDA

For comparisons with the original training run, use
`configs/train/csp_mp20_preserve.yaml`. It inherits the MP-20 training
settings, including whole-model compilation, the original AdamW update and
FP32 gradient reduction. During training each layer computes its own edge
features. Validation and sampling reuse fixed edge features within each
forward pass. The trainable projections remain independent in every layer.
Four CPU processes match validation structures and checkpoint writes run
asynchronously. Use `--set sampling.csp_match_workers=1` on CPU-limited hosts.

The default is four GPUs with 64 structures per GPU. These commands keep
the global batch at 256 and use separate directories for auto-resume.

```bash
# One GPU
fieldforge train -c configs/train/csp_mp20_preserve.yaml \
    --set launcher.nproc_per_node=1 --set optim.batch_size=256 \
    --set output_dir=outputs/train_csp/FF_csp_mp20_preserve_single

# Two GPUs
fieldforge train -c configs/train/csp_mp20_preserve.yaml \
    --set launcher.nproc_per_node=2 --set optim.batch_size=128 \
    --set output_dir=outputs/train_csp/FF_csp_mp20_preserve_dual
```

Both configurations retain 2,500,000 steps, validation every 500 steps,
sampling every 5,000 steps and numbered checkpoints every 250,000 steps.
Carry over any run-specific `checkpoint.extra_ckpt_steps` overrides.
Keep GPU count, batch size per GPU and software versions fixed when comparing runs.

**Online sampling caveat.** With a compiled or DDP-wrapped model, the wrapper
can prefix parameter names so the historical online `sample_ema` path samples
ordinary weights. This can affect which step is saved to `best.pt`. The EMA
is updated and saved from the unwrapped model. For EMA comparisons, evaluate
the same numbered checkpoints with `configs/eval/csp_mp20.yaml` and
`sample_mode=ema` offline.

For a separate speed experiment, `configs/train/csp_mp20_fast.yaml` enables
fused AdamW, shared edge features during training and asynchronous writes.
It defaults to serial matching. On multiple GPUs, the optional
`--set optim.ddp_bf16_compress=true` compresses gradient buckets and requires
BF16 support in both the GPUs and NCCL. These changes can affect rounding
and the training trajectory. Use a distinct output directory for each run.

### SFT post-training (weights-only warm start)

```bash
fieldforge train -c configs/train/sft_dng.yaml
```

`configs/train/sft_dng.yaml` is the on-hull SFT recipe for the DNG main line: starting from
the trained base model (`step_1500000.pt` from `dng.yaml`), it does a **weights-only warm
start** and fine-tunes briefly on the 5000 rows of MP-20 train with the lowest
`e_above_hull` (lr 3e-5 / warmup 1000 / 50k steps / global batch 128), saving a ckpt every
5000 steps; the step used for the reported numbers is picked by evaluating each ckpt offline
with `configs/eval/dng.yaml`.

Two key fields—do not get them wrong when modifying the recipe:

- **`init_from` (not `resume`)**: loads only the model + EMA from the donor ckpt; the
  optimizer / LR schedule are fresh and the step counter starts at 0. `resume` is a full
  restore (continuing from the donor's step and LR phase); the two are mutually exclusive,
  and giving both is rejected by `validate_args`. The donor's `type_encoding` must match the
  one used in this training run (the encoding determines the embedding dimension, so a
  cross-encoding warm start errors out immediately). auto-resume takes higher priority: if
  `output_dir` already contains its own `step_*.pt` (an SFT run rerun after being
  interrupted), it resumes from its own checkpoint, `init_from` is ignored and a notice is
  printed; only `--set resume=none` forces a fresh warm start from the base model.
- **`metrics_data_root` must stay at the full `data/mp20`**: if the reference set for
  novelty / uniqueness / wdist were switched to the 5000-row subset as well, the 22,000
  structures that were filtered out would be judged novel, inflating novel / UN / MSUN across
  the board and making the numbers incomparable to the base model. This value is stored in
  the ckpt's `model_args` and inherited automatically by offline evaluation, so it does not
  need to be passed again.

`build_sft_subset` supports four selection modes (`random`, `on_hull`, `low_hull`, and `qb`).
`--dataset-root` writes the result directly as a training directory (same layout as
`data/mp20`: `raw/{train,val,test}.csv`, with val/test copied verbatim from mp20 and only
train replaced by the filtered rows):

```bash
# the lowhull subset used by sft_dng.yaml: the 5000 rows with the lowest E_hull (MP-20 train has 11959 rows with E_hull=0; ties are broken by taking the first 5000 in stable-sort order)
python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv \
    --mode low_hull --target-size 5000 --output data/mp20_sft_lowhull/selection.csv --dataset-root data/mp20_sft_lowhull
# random control of the same size
python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv \
    --mode random --target-size 5000 --seed 42 --output data/mp20_sft_random/selection.csv --dataset-root data/mp20_sft_random
```

To **reproduce row-for-row the subset used for the reported numbers in the table below**, use
the id list shipped with the repo (tied on-hull rows sort differently across pandas versions;
the 5000 rows recomputed by `--mode low_hull` differ from the original list in 54 tied rows,
all with E_hull=0):

```bash
python -m fieldforge.core.datasets.build_sft_subset --input data/mp20/raw/train.csv \
    --ids-file configs/sft/mp20_sft_lowhull_5000_ids.txt --output data/mp20_sft_lowhull/selection.csv --dataset-root data/mp20_sft_lowhull
```

Local DNG results on the 10-seed pool (10 seeds × 1000 generated / 250 relaxed, intersection
protocol, `configs/eval/lematbench.yaml` protocol), base model = `dng_FF` step 1,500,000:

| Model | MSUN | SUN | stable | metastable | novel |
|---|---|---|---|---|---|
| Base FF@1.5M | 0.5532 | 0.1040 | 0.1440 | 0.7360 | 0.8176 |
| + lowhull 5k SFT @20k | 0.5644 | 0.1564 | 0.2208 | 0.7816 | 0.7840 |
| + random 5k SFT @10k (control) | 0.5496 | 0.1044 | 0.1460 | 0.7444 | 0.8024 |

`sft_dng.yaml` turns `best_ckpt` off: training-time MSUN-based checkpoint selection only
switches on after `no_thermo_before_steps` (90000), so within 50k steps the selector would
fall back to val_loss on the full mp20, which rewards "minimal drift from mp20"—the opposite
of the SFT objective—so best.pt would be meaningless.

## 2. Evaluation

The examples use the default training paths for `best.pt`. Substitute the file you want to evaluate. Full DNG evaluation requires the phase diagram and batch NequIP model in section 3. Use fast evaluation below to skip these dependencies.

DNG and CSP use **different output-directory flags**—`report_dir` for DNG and `output_dir`
for CSP—and they are not interchangeable (using the wrong flag name does not raise an error;
`config_to_args` just skips it as an "unrecognized key" with a warning and the output
silently lands in the default directory):

```bash
fieldforge eval -c configs/eval/dng.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt --set report_dir=outputs/eval_dng/myrun
fieldforge eval -c configs/eval/csp_mp20.yaml --ckpt outputs/train_csp/FF_csp_mp20/checkpoints/best.pt --set output_dir=outputs/eval_csp/myrun
fieldforge eval -c configs/eval/csp_mpts.yaml --ckpt outputs/train_csp/FF_csp_mpts/checkpoints/best.pt --set output_dir=outputs/eval_csp/myrun_mpts
```

When `report_dir`/`output_dir` is not given, it is derived automatically as
`outputs/{eval_dng,eval_csp}/<run_name>_aa<AA>_<THERMO_COUNT>` (the protocol parameters are
written straight into the directory name). Provide a checkpoint via `--ckpt`, `--model` or the
`train_output_dir` configuration field. Evaluation stops if no source is supplied.

The evaluation YAML files define local protocols. DNG writes `metrics.json` and
CSP writes `csp_eval_<split>.json`. See section 4 for how local metrics differ
from the paper's LeMat-GenBench results.

**Fast evaluation** (skips the slow NequIP relaxation and produces
validity/unique/novel/UN/wdist within minutes, with no stable/SUN/MSUN fields):

```bash
fieldforge eval -c configs/eval/dng_fast.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt
# equivalent to configs/eval/dng.yaml --set thermo_count=0
```

**Show the metrics table** (only understands DNG's `metrics.json`; the CSP output is
`<output_dir>/csp_eval_<split>.json`, which is small enough to read directly or with
`jq`—`fieldforge table` does not parse it):

```bash
fieldforge table outputs/eval_dng/myrun                 # recursively finds metrics.json in subdirectories
fieldforge table outputs/eval_dng/myrun --format markdown
```

If CSP is run in shards with `--index_start`/`--limit` (a large test split spread across
several GPUs), merge the shard results with `fieldforge.core.scripts.merge_csp_shards`—
match_rate is weighted by the number of problems and mean_rms by the number of matches; the
two weights differ, so a plain average would silently skew the numbers:

```bash
.venv/bin/python -m fieldforge.core.scripts.merge_csp_shards outputs/eval_csp/myrun/shard*
```

**LeMat-Bench submission structures** (N-seed slices, producing a submittable pool of
relaxed CIFs):

```bash
fieldforge eval -c configs/eval/lematbench.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt --set report_dir=outputs/eval_dng/myrun_lemat
```

In `configs/eval/lematbench.yaml`, `num_samples`/`thermo_count` are **totals** (defaults
10000/2500) and `seeds` is a list of seeds (10 by default); the CLI integer-divides the
totals by `len(seeds)` into per-seed shares, runs once per seed with `run_name` fixed to
`seed_<S>`, and writes the outputs to `<report_dir>/seed_<S>/`. **When the total is not
divisible by the number of seeds, no error is raised**: integer division rounds down, a
warning stating "how many are missing" is printed to stderr, and the run continues—the
protocol invariants (total generated / total relaxed) do not hold for such an N; the only
difference is that this is now printed rather than happening silently. After the runs
finish, aggregate manually (merge the full pool and recompute U/N and MSUN/SUN under the
intersection protocol):

```bash
.venv/bin/python -m fieldforge.core.scripts.aggregate_10seed_lemat --report_dir outputs/eval_dng/myrun_lemat
```

Before reporting pooled scores, verify that every seed completed and every CIF is readable
and paired with its energy record. The default run should contain 10 seeds and 2,500 relaxed
structures. Missing, unreadable or filtered structures can change the denominator or misalign
structures with their energies. Check the per-seed results if any records are missing.

**Pure offline sampling** (structures only, without running the evaluation stack):

```bash
fieldforge sample -c configs/eval/dng.yaml --ckpt outputs/train_dng/dng_FF/checkpoints/best.pt --set output_dir=outputs/sample/myrun --set num_samples=256
```

By default it writes `samples.pt`/`samples.xyz`/`summary.json`; the `sample` parser does not
recognize the thermo/nequip protocol fields in the eval config and prints one "unrecognized
key" warning for each before ignoring them, which is expected behavior.

## 3. Thermo stability backends

Stability evaluation (e-above-hull → metastable/stable/MSUN) can use either CHGNet or NequIP.
The CLI defaults to CHGNet. The full DNG evaluation YAML selects NequIP.

**Phase diagram (hull)**: both backends need the MP phase-diagram pickle
`2023-02-07-ppd-mp.pkl`; the config points by default to
`data/mp20/hull/2023-02-07-ppd-mp.pkl` (the `thermo_ppd_mp` field). Size: the pickle itself
is about 2 GB (the compressed `.pkl.gz` on Figshare is about 220 MB).

**Source**: Matbench Discovery v1.0.0 (Figshare):

<https://figshare.com/articles/dataset/Matbench_Discovery_v1_0_0/22715158?file=40344436>

After downloading, place it at `data/mp20/hull/2023-02-07-ppd-mp.pkl` (if you get a
`.pkl.gz`, just decompress it; `thermo_ppd_mp` also accepts pointing directly at the `.gz`).
It is Materials Project phase-diagram data processed with pymatgen and embeds a reference to
the `MaterialsProject2020Compatibility` correction class—which is also where the default
`--thermo_ehull_method mp2020_like` protocol comes from.

⚠ **It is not covered by `fieldforge download`**: `--datasets all` only fetches the three
crystal-structure datasets `mp20`/`alex_mp20`/`mpts_52` (see
`datasets/download.py::VALID_DATASETS`) and does not download the hull pickle—that file is
subject to Matbench Discovery's own license and citation requirements, so please obtain it
yourself from the Figshare page above.

**You can still run without this file**: without it, `thermo_stable_rate`/`SUN`/`MSUN`
(DNG's headline stability metrics) cannot be computed, but fast evaluation is
unaffected—`fieldforge eval -c configs/eval/dng_fast.yaml` (or any eval config with
`--set thermo_count=0` added) skips the NequIP/CHGNet relaxation, computes only
validity/unique/novel/UN/wdist, and finishes within minutes.

The following examples require CUDA. Compile only the target you need.

**NequIP**: the model used is
[NequIP-OAM-L v0.1](https://www.nequip.net/models/mir-group/NequIP-OAM-L:0.1) (released by
mir-group; see NOTICE). The `mir-group/NequIP-OAM-L:0.1` below is nequip's model-zoo
identifier; `nequip-compile` fetches the weights on its own, so you do not need to download
any file manually.

It must be pre-compiled to `.nequip.pt2` (`nequip_compile_path` points to a single file /
directory / glob; the default glob is `data/mlip/nequip/*.nequip.pt2`); `--target` and
`nequip_relax_mode` must be paired:

```bash
mkdir -p data/mlip/nequip
# batch relaxation (the main-line eval uses this, --nequip_relax_mode batch)
nequip-compile mir-group/NequIP-OAM-L:0.1 \
  data/mlip/nequip/NequIP-OAM-L-batch.nequip.pt2 \
  --mode aotinductor --device cuda --target batch

# sequential relaxation (--nequip_relax_mode sequential)
nequip-compile mir-group/NequIP-OAM-L:0.1 \
  data/mlip/nequip/NequIP-OAM-L-ase.nequip.pt2 \
  --mode aotinductor --device cuda --target ase
```

That is, `--target ase` corresponds to `nequip_relax_mode: sequential` and `--target batch`
to `nequip_relax_mode: batch`; the two must not be mixed (using a mismatched artifact errors
out at startup rather than silently producing wrong numbers).

## 4. Metric definitions and key conventions (read before comparing numbers)

**Local DNG and LeMat-GenBench use different definitions of MSUN.** Local DNG
counts structures at or below 0 eV/atom above the hull as stable and those at or
below 0.1 eV/atom as metastable, including stable structures. Local MSUN therefore
includes SUN. Adding them would double-count stable structures. The paper's
LeMat-GenBench results use separate stable and metastable bins. Check which
protocol produced each result before comparing values.

1. **SUN/MSUN use the intersection protocol within the relaxed pool, not the product
   protocol**: relaxed pool = the first `thermo_count` buildable structures;
   `eval/thermo_{stable,metastable}_rate` = the overall rate over the relaxed set; U/N are
   **recomputed separately on the post-relaxation pool** (deduplication within the pool +
   novelty against the training set); SUN/MSUN = the number of structures satisfying S∧U∧N
   simultaneously ÷ the total number relaxed (failed relaxations count as unstable in the
   denominator). Self-check: `meta.sun_definition == "relaxed_pool_intersection"` in
   `metrics.json`. The top-level `unique`/`novel`/`un_rate` are whole-batch
   **generation-side** metrics; they are not the same thing as the in-pool U/N protocol, so
   do not mix them up.

2. **⚠ The old protocol of multiplying marginal rates has been removed from the code
   entirely**: `metastable_rate × un_rate` used to be output under two keys,
   `marginal_product/*` (eval) and `pool_MSUN_DEPRECATED_product` (10-seed aggregation), both
   of which are now gone. It had two fatal flaws: the two factors come from **different
   pools** (the relaxed pool of `thermo_count` vs. the full generated pool of `num_samples`),
   so their product is undefined; and it assumes stability and U∧N are independent, whereas
   they are measured to be **negatively correlated** (the more stable a structure, the more
   likely it already exists in MP and hence the less novel it is), systematically inflating
   MSUN by about +0.05 and SUN by about +0.02. If an old `metrics.json` you have still
   contains these two keys, it must not be compared against the intersection protocol of
   point 1.

3. **There is only one thermo-pool protocol, and it is fixed**: the only current
   implementation is "relaxed pool = the first `thermo_count` buildable structures"
   (matching the behavior of the historical evaluation script with `THERMO_POOL=all`; the
   `un` protocol—filter for unique+novel first, then relax—is no longer an option in the
   code). If you still have results produced under the old protocol (e.g. files under the
   historical `old_eval/` directory, or the product protocol of point 2), do not compare them
   directly against a new `metrics.json`—the numbers look like the same metric, but a
   different `meta.sun_definition` means a different algorithm, and you would misread "the
   protocol changed" as "the model regressed".

4. **`--type_encoding` on the main lines: DNG uses `subatomic_tokenizer_pca_16`, not the
   argparse default `atomic_number`; CSP does indeed use `atomic_number`** (each is already
   configured in `configs/train/{dng,csp_mp20,csp_mpts}.yaml`). Before diagnosing or reusing
   a ckpt, you must read its top-level `ckpt['type_encoding']` field to verify the encoding
   rather than assuming the default—the PCA model decodes by cosine nearest-neighbor
   snapping, not argmax; applying the one-hot argmax decode to a PCA model makes every
   prediction land on light elements and comp_valid collapses spuriously. Continuing
   training of the same ckpt across encodings is invalid; you must train from scratch.

   Each new training, SFT and GRPO checkpoint stores the exact FP32 element vectors in
   `ckpt["element_codebook"]`. Row `Z - 1` represents atomic number `Z`. The DNG table
   has shape `(94, 16)`. Padding is always zero and the learned MiAd vector stays in
   the model weights. Resume, warm start, evaluation and sampling use the saved table
   without fitting PCA again. Keep this field together with `type_encoding` and
   `type_dim` when exporting weights.

   The loader also recognizes the earlier field name `type_encoding_table`.
   Checkpoints without either table trigger a warning and rebuild locally. To make a
   portable copy of a trusted legacy checkpoint, run the following once in the
   original training environment. A different environment may produce different PCA
   vectors, and the weights alone cannot recover the original table.

   ```python
   import torch
   from fieldforge.core.common.checkpoint import type_encoding_fields, type_encoding_from_ckpt

   ckpt = torch.load("final.pt", map_location="cpu", weights_only=False)
   ckpt.update(type_encoding_fields(type_encoding_from_ckpt(ckpt)))
   torch.save(ckpt, "final_with_codebook.pt")
   ```

5. **Noise is added only during training; sampling/generation never injects noise**:
   training-time path noise injection is controlled by `rf_train_noise_*` (already
   configured in `configs/base.yaml`); every `configs/eval/*.yaml` explicitly sets
   `rf_stochastic_eta_{type,frac,lat}` to `0.0` (deterministic sampling). Injecting noise at
   generation time only blurs the geometry and lowers validity, so do not turn it on
   manually.

6. **DNG evaluation enables anti-annealing by default (`rf_aa_coords: 4`); CSP disables it
   by default**: `dng.yaml` / `dng_fast.yaml` / `lematbench.yaml` under `configs/eval/` all
   set `rf_aa_coords: 4`—this is the **reporting protocol**, not a neutral "off state". It
   amplifies the fractional-coordinate drift during sampling by `scale(t)=1+aa·t`, and the
   measured costs and benefits are both clear-cut: MSUN +0.05 / stable +0.016 /
   valid +0.024 / E-above-hull −0.026, but novel −0.054 / U.N. −0.060, and wdist gets worse
   across the board (element frequency 0.64→1.12, density 0.115→0.228). This is based on a
   consistent trend across 13 ckpts from two independent training runs, not the tuning
   result of a single ckpt. For an aa=0 control, add `--set rf_aa_coords=0` (remember to
   change `run_name` along with it, otherwise the previous output is overwritten).
   🚨 If you report both a SUN/MSUN table and a wdist table, both tables must use the same
   aa value.
   ⚠ `configs/eval/csp_{mp20,mpts}.yaml` **deliberately keep aa=0**—on CSP the optimal aa
   drifts between 4/6/8/12 depending on the recipe; it is a hyperparameter re-swept per ckpt
   rather than a fixed protocol, and baking it into the shared config would skew the other
   ckpts.

7. **LeMat-Bench submissions must be sampled at random from the full batch, never
   pre-filtered from the UN subset** (pre-filtering for novel+unique introduces bias). The
   invocation corresponding to `configs/eval/lematbench.yaml` does no filtering at all and
   can be used as is; if you write your own script to produce submission structures,
   preserve this invariant.

8. **Thermo backend dependencies**: the MP phase-diagram pickle `2023-02-07-ppd-mp.pkl`
   (needed by both backends); NequIP additionally needs a pre-compiled `.nequip.pt2`, and
   `--target ase` must be paired with `nequip_relax_mode: sequential` and `--target batch`
   with `nequip_relax_mode: batch` (see the previous section).

9. **When `--set` overrides an already-grouped key, you must use the dotted path** (e.g.
   `--set sampling.sample_frequency=999`); a bare key name causes a name collision at the
   flattening stage with the same-named key inside the group and exits with an error
   immediately (see the
   "1. Training" section for the full error text). This is a known rough edge in the UX, not
   a bug.

10. **`num_samples`/`thermo_count` in `configs/eval/lematbench.yaml` are totals, not
   per-seed shares**; the CLI integer-divides them by `len(seeds)` to get the per-seed share.
   When the total is not divisible by the number of seeds, a stderr warning is printed and
   the run continues with the floor-truncated value instead of aborting with an error—the
   protocol invariant (total generated = share × number of seeds) does not hold for such an
   N; the warning merely makes this visible.

## 5. Output directory layout

**Training** (`--output_dir`, already configured in each of
`configs/train/{dng,csp_mp20,csp_mpts}.yaml`):

```
outputs/train_dng/dng_FF/                  (or outputs/train_csp/FF_csp_mp20/ , FF_csp_mpts/)
├── checkpoints/
│   ├── best.pt              # the best ckpt tracked by the selector when best_ckpt is enabled
│   ├── final.pt
│   ├── step_<N>.pt          # every ckpt_every steps
│   └── step_latest.pt / epoch_latest.pt
├── samples/<tag>_step_<step>/...
└── train.log
```

**DNG evaluation** (`--set report_dir=...`; if not given, derived automatically as
`outputs/eval_dng/<run_name>_aa<AA>_<THERMO_COUNT>`):

```
<report_dir>/
└── <run_name>/                # eval_<timestamp> unless --set run_name=... is given explicitly
    ├── metrics.json           # what fieldforge table reads; meta.sun_definition lives here
    ├── samples.pt             # when save_samples_pt is enabled
    └── relaxed_samples/*.cif  # when save_all_relaxed is enabled
```

**CSP evaluation** (`--set output_dir=...`): `<output_dir>/csp_eval_<split>.json`.

**LeMat-Bench**: `<report_dir>/seed_<S>/...` (per seed); after aggregation,
`<report_dir>/lemat_pool/` (merged CIFs, the submission) + `<report_dir>/aggregate.json`.

## Tests

The reproduction test suite in `tests/test_reproduction.py` runs each reproduction path
from this README once—SFT subset construction, PT (`dng.yaml`) → SFT warm start
(`sft_dng.yaml`), CSP (`csp_mp20.yaml`), `fieldforge eval / sample`, and GRPO RL (two
rounds). It uses 24 synthetic MP-20 structures, a tiny model of a few tens of KB, and the
CPU. Runtime depends on dependency import times and storage speed. Run it after setting up
the environment—if it passes, the entry points, configs and checkpoint format all work on
your machine:

```bash
uv run --extra rl --group dev pytest tests/ -q
```

If importing AMD raises a Numba cache error in a read-only environment,
run `export NUMBA_CACHE_DIR="$(mktemp -d)"` before retrying.

The reproduction test in `tests/test_reproduction.py` replaces NequIP and AMD with stubs, so it runs without installing `--extra rl`;
the check of the real reward chain is the `PREPARE_ONLY=1` pre-flight check in
[`scripts/rl/mp20/README.md`](scripts/rl/mp20/README.md).

`ruff.toml` defines the full rule set (`select = ["E", "F", "I", "UP", "B"]`), but CI
(`.github/workflows/ci.yml`) currently enforces only the F category (pyflakes—deterministic
errors such as unused imports/variables and undefined names):

```bash
ruff check --select F src/ tests/
```

To reproduce the same check locally:

```bash
uv run ruff check --select F src/ tests/
```

CI checks Ruff’s F rules. To include style checks, run `ruff check src/ tests/`.

## RL paper reproduction

RL (GRPO post-training) is part of the `fieldforge` package; it directly reuses the core
model, flow, data and thermodynamics code and contains only the GRPO training logic itself:

- GRPO implementation: [`src/fieldforge/rl`](src/fieldforge/rl), single entry point `fieldforge-rl-train`
- Methods and paper recipes: [`configs/rl`](configs/rl); strict-625 local evaluation protocol:
  [`configs/eval/strict625.yaml`](configs/eval/strict625.yaml)
- Launch and strict-evaluation scripts: [`scripts/rl`](scripts/rl)
- Method and evaluation notes: [`docs/rl`](docs/rl)

Sampling and evaluation of RL checkpoints go through the core `fieldforge sample` /
`fieldforge eval` (iteration ckpts contain no EMA weights, so pass
`--set sample_mode=regular`); the strict-625 evaluation engine takes exactly 625 relaxed
structures from the `fieldforge eval` output and hands them to LeMat-GenBench (MACE).

After installing the extra RL dependencies, bind the checkpoint, data, interatomic potential
and evaluation cache as described in [`scripts/rl/mp20/README.md`](scripts/rl/mp20/README.md),
and the MP20 main-text method can be launched from the repo root:

```bash
uv sync --extra rl --group dev
BATCH_TAG=paper_repro_r1 GPU_LIST=0,1,2,3 \
  bash scripts/rl/mp20/reproduce.sh
```

For a new SFT checkpoint, see [single-GPU FP32 GRPO training](scripts/rl/mp20/README.md#single-gpu-fp32-training-with-a-new-sft-checkpoint).
The fast launcher reuses policy outputs, compiles Transformer blocks and uses fused AdamW.

Large backbone / RL checkpoints, datasets and interatomic potentials are not checked into
Git; the launch script binds them by SHA256. The paper's structure evidence bundle (10 seeds
× 250 relaxed CIFs) is not shipped with the repo.

## Citation

If you use FieldForge, please cite [our paper](https://arxiv.org/abs/2612.26436).

```bibtex
@misc{pi2026fieldforge,
  title = {{FieldForge}: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation},
  author = {Jiahao Pi and Yijun Li and Shiqian Tan and Caiyuan Ye and Canhui Li and Hanyu Gao and Quansheng Wu and Chenlin Chai},
  year = {2026},
  eprint = {2612.26436},
  archivePrefix = {arXiv},
  primaryClass = {cond-mat.mtrl-sci},
  url = {https://arxiv.org/abs/2612.26436}
}
```
