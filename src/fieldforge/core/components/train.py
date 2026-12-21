from __future__ import annotations

import argparse
import datetime
import math
import multiprocessing
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from fieldforge.core.datasets.statistics import (
    compute_allowed_elements,
    compute_dataset_element_distribution,
    dataset_to_structures,
    ensure_dataset_splits,
    sample_input_stats,
)
from fieldforge.core.common.ema import EMA

from fieldforge.core.datasets.mp20_tokens import (
    MP20Tokens,
    collate_mp20_tokens,
    VZ,
)

from fieldforge.core.models.fieldforge.type_encoding import build_type_encoding
from fieldforge.core.datasets.lattice_repr import y1_to_lattice_latent

from fieldforge.core.metrics.structure_stats import collect_structure_stats
from fieldforge.core.calculate.hull import StabilityLogger, _ThermoConfig
from fieldforge.core.common.logger import init_wandb, log_metrics, setup_file_logging
from fieldforge.core.common.seeding import seed_everything, seed_dataloader_worker
from fieldforge.core.common.checkpoint import (
    BestCkptState,
    CheckpointWriter,
    restore_best_ckpt,
    load_model_state_compat,
    load_warm_start,
    _build_best_candidate,
    build_val_fallback_candidate,
    maybe_update_best_ckpt,
    resolve_post_training_eval_ckpt,
    select_primary_candidate_from_sampling,
    type_encoding_fields,
    type_encoding_from_ckpt,
)

from fieldforge.core.modules.flow import (
    sample_t as rf_sample_t,
    flow_interpolate,
    flow_forward,
    compute_flow_loss,
    apply_flow_whiten,
    undo_flow_whiten,
    wrap_frac_delta,
    zero_mean_frac,
    sb_velocity_correction,
)
from fieldforge.core.models.fieldforge.model import FieldForgeModel
from fieldforge.core.components.runtime import (
    SamplingContext,
    SamplingRequest,
    generate_sampling_batch,
    evaluate_dng_sampling_batch,
    evaluate_csp_sampling_batch,
    maybe_use_ema,
    _build_sampling_runs,
)

_build_best_candidate = _build_best_candidate
_BestCkptState = BestCkptState
_build_val_fallback_candidate = build_val_fallback_candidate
_maybe_update_best_ckpt = maybe_update_best_ckpt
_select_primary_candidate_from_sampling = select_primary_candidate_from_sampling
_resolve_post_training_eval_ckpt = resolve_post_training_eval_ckpt
_compute_allowed_elements = compute_allowed_elements
_dataset_to_structures = dataset_to_structures


class _TrainingDataset(Dataset):
    """Keep workers alive while preserving the per-epoch RNG of fresh workers."""

    def __init__(self, dataset):
        self.dataset = dataset
        self._seed = torch.full((), -1, dtype=torch.int64).share_memory_()
        self._last_seed = -1

    def __len__(self):
        return len(self.dataset)

    def next_epoch(self, generator):
        # The first iter(loader) draws this seed itself, before the shuffle.
        # Persistent workers skip that draw on reset. Publish it only after
        # the previous iterator has drained and before enqueuing new indices.
        self._seed.random_(generator=generator)

    def __getitems__(self, indices):
        seed = self._seed.item()
        if seed != self._last_seed:
            worker_id = get_worker_info().id
            torch.random.default_generator.manual_seed(seed + worker_id)
            seed_dataloader_worker(worker_id)
            self._last_seed = seed
        return [self.dataset[i] for i in indices]


def _collate_training_batch(items, *, encoding, mirage):
    """Validate and encode on CPU workers before DataLoader pins the batch."""
    batch = collate_mp20_tokens(items)
    batch["type_clean"] = encoding.encode_from_A0(batch.pop("A0"), batch["pad_mask"])
    if mirage:
        # CPU nonzero avoids a device sync for boolean indexing. Keep the same
        # row order and reduction over mirage tokens in the embedding backward.
        batch["mirage_indices"] = batch["pad_mask"].nonzero().T.contiguous()
    # Counts below use the real-atom mask even during mirage infusion.
    del batch["num_atoms"], batch["mp_id"]
    return batch


def _wrap_ddp(
    model: torch.nn.Module, local_rank: int, *, bf16_compress: bool = False
) -> DDP:
    """Synchronize FieldForge parameters and fixed buffers once at startup."""
    wrapped = DDP(model, device_ids=[local_rank])
    # Keep DDP's initial sync, including random Fourier projections. The
    # frequencies, RoPE axes and GEM geometry tables never change in forward.
    # Every rank loads the same checkpoint. A model with running statistics
    # would need per-forward buffer broadcasts again.
    wrapped.broadcast_buffers = False
    if bf16_compress:
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

        wrapped.register_comm_hook(state=None, hook=bf16_compress_hook)
    return wrapped


def _compile_blocks(model: FieldForgeModel) -> None:
    model.trunk.compile_blocks(training_only=True)


def _build_count_distribution(dataset, nmax: int) -> torch.Tensor:
    counts = torch.zeros(nmax + 1, dtype=torch.float64)
    for i in range(len(dataset)):
        n = int(dataset[i]["num_atoms"])
        if 1 <= n <= nmax:
            counts[n] += 1
    if counts[1:].sum() == 0:
        raise ValueError("No valid num_atoms found for count distribution.")
    probs = counts[1:] / counts[1:].sum()
    return probs


def _serialize_stats(stats: dict[str, torch.Tensor]) -> dict[str, list[float]]:
    return {
        key: [float(x) for x in value.detach().cpu().to(dtype=torch.float64).tolist()]
        for key, value in stats.items()
    }


def _tensorize_stats(
    stats: dict[str, list[float]] | None,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    if not stats:
        return None
    return {
        key: torch.tensor(value, device=device, dtype=torch.float32)
        for key, value in stats.items()
    }

def main(args: argparse.Namespace | None = None) -> int:
    from fieldforge.core._config import build_parser, validate_args
    parser = build_parser()
    if args is None:
        args = parser.parse_args()
    validate_args(args, parser)
    # Spawn lazily on the first evaluation. Never fork a live CUDA process.
    # Reuse the workers across evaluations and shut them down even on failure.
    pool = nullcontext()
    if args.csp and args.csp_match_workers > 1 and int(os.environ.get("LOCAL_RANK", 0)) == 0:
        pool = ProcessPoolExecutor(
            max_workers=args.csp_match_workers, mp_context=multiprocessing.get_context("spawn")
        )
    with CheckpointWriter(args.async_ckpt) as writer, pool as match_pool:
        return _train(args, writer, match_pool)


def _train(
    args: argparse.Namespace, writer: CheckpointWriter, match_pool: ProcessPoolExecutor | None
) -> int:
    nmax = args.nmax

    # --- DDP setup (added for multi-GPU) ---
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    if is_distributed:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
        torch.cuda.set_device(local_rank)
    is_main = (local_rank == 0)
    # --- end DDP setup ---

    if is_main:
        # Write train.log to disk: replaces the bash `2>&1 | tee -a "$OUT_DIR/train.log"`.
        # Must be called before the first print below so the seed/DDP info is captured as well.
        setup_file_logging(args.output_dir)

    seed_everything(args.seed, deterministic=args.deterministic)
    # print(f"[seed] seed={args.seed} deterministic={bool(args.deterministic)}")  # original
    if is_main:
        print(f"[seed] seed={args.seed} deterministic={bool(args.deterministic)}")
    if is_distributed:
        print(f"[ddp] rank={local_rank}/{world_size}")

    # device = torch.device(args.device if torch.cuda.is_available() else "cpu")  # original
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    metrics_data_root = (
        str(args.metrics_data_root)
        if args.metrics_data_root is not None
        else str(args.data_root)
    )
    metrics_dataset_name = (
        str(args.metrics_dataset_name)
        if args.metrics_dataset_name is not None
        else str(args.dataset_name)
    )
    args.metrics_data_root = metrics_data_root
    args.metrics_dataset_name = metrics_dataset_name

    has_split = ensure_dataset_splits(args.data_root, args.dataset_name)

    with_cs = args.cs_conditioning != "off"
    ds = MP20Tokens(
        root=args.data_root,
        augment_translate=True,
        split="train" if has_split else "all",
        nmax=nmax,
        mirage_infusion=args.use_mirage_infusion,
        with_crystal_system=with_cs,
    )
    val_ds = MP20Tokens(
        root=args.data_root,
        augment_translate=False,
        split="val" if has_split else "all",
        nmax=nmax,
        mirage_infusion=args.use_mirage_infusion,
        with_crystal_system=with_cs,
    )
    ref_ds = MP20Tokens(
        root=args.data_root,
        augment_translate=False,
        split="train" if has_split else "all",
        nmax=nmax,
    )
    train_element_dist = compute_dataset_element_distribution(ds)
    train_allowed_mask = compute_allowed_elements(ds)

    print(
        f"Dataset split sizes ({args.dataset_name}, nmax={nmax}):",
        f"train={len(ds)}",
        f"val={len(val_ds)}",
    )
    same_metrics_source = (
        metrics_dataset_name == str(args.dataset_name)
        and Path(metrics_data_root).resolve() == Path(args.data_root).resolve()
    )
    if not args.csp:
        if same_metrics_source:
            print(
                "[eval] Metric references will reuse the training dataset "
                f"({metrics_dataset_name} @ {metrics_data_root})."
            )
        else:
            print(
                "[eval] Metric references will use a separate dataset "
                f"({metrics_dataset_name} @ {metrics_data_root})."
            )

    # Restore before computing whitening statistics. Reuse this load for weights and EMA.
    source_path = args.resume or args.init_from
    source_ckpt = None
    if source_path:
        source_ckpt = torch.load(source_path, map_location=device, weights_only=False)
        type_encoding = type_encoding_from_ckpt(source_ckpt, expected=args.type_encoding)
    elif args.initial_codebook:
        table = torch.load(args.initial_codebook, map_location="cpu", weights_only=True)
        type_encoding = type_encoding_from_ckpt(
            {"element_codebook": table}, expected=args.type_encoding
        )
    else:
        type_encoding = build_type_encoding(args.type_encoding, vz=VZ)
    if is_distributed and (source_ckpt is None or "element_codebook" not in source_ckpt):
        # Fresh and legacy runs may fit different PCA bases on different hosts.
        table = type_encoding.snap_table.to(device)
        dist.broadcast(table, src=0)
        type_encoding.snap_table.copy_(table)

    collate = partial(
        _collate_training_batch, encoding=type_encoding, mirage=args.use_mirage_infusion
    )
    train_loader_gen = torch.Generator()
    train_loader_gen.manual_seed(int(args.seed))

    train_sampler = DistributedSampler(ds, shuffle=True, seed=args.seed) if is_distributed else None

    loader = DataLoader(
        _TrainingDataset(ds) if args.num_workers > 0 else ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        # Under --deterministic, pass the generator for DDP too: the workers' base_seed is drawn
        # from it rather than from the global torch RNG. Otherwise, after resume restores the RNG
        # and then calls iter(dl), the worker seeds differ from the uninterrupted run —
        # mirage_infusion's random coordinates come from torch.rand inside the worker, so the data
        # itself changes and the loss of the first resumed step diverges immediately.
        # Without --deterministic the original behavior is kept (None under DDP): zero impact.
        generator=(
            train_loader_gen
            if (train_sampler is None or args.deterministic)
            else None
        ),
        worker_init_fn=seed_dataloader_worker,
    )

    def _infinite_loader(dl, start_epoch: int = 0, skip_batches: int = 0):
        # start_epoch / skip_batches let resume pick up at the exact batch where it was interrupted
        # instead of replaying from the start: restoring the epoch alone only reproduces the
        # DistributedSampler's per-epoch shuffle order; the position within the epoch must be
        # recovered by skipping batches. Skip only in the first epoch after resume, then iterate
        # full epochs normally.
        epoch = start_epoch
        while True:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)  # different shuffle per epoch in DDP
            # Under --deterministic, make the worker seed a pure function f(seed, epoch), independent
            # of "how many random numbers were consumed before", so the data stream of a loader
            # rebuilt after resume matches the uninterrupted run.
            # Without the flag the generator is left untouched, keeping the original behavior.
            if args.deterministic:
                train_loader_gen.manual_seed(int(args.seed) + epoch)
            if dl.persistent_workers and epoch > start_epoch:
                dl.dataset.next_epoch(dl.generator)
            it = iter(dl)
            for _ in range(skip_batches):
                if next(it, None) is None:
                    break
            skip_batches = 0
            yield from it
            epoch += 1

    steps_per_epoch = max(1, len(loader))
    # data_iter is built after the resume branch — it needs start_step to compute the resume position.
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    rf_whiten_stats_cpu: dict[str, list[float]] | None = None
    if args.rf_whiten != "none":
        stats_samples = (
            len(ds)
            if int(args.rf_whiten_stats_samples) <= 0
            else min(int(args.rf_whiten_stats_samples), len(ds))
        )
        rf_stats = sample_input_stats(
            ds,
            sample_size=stats_samples,
            type_encoding=type_encoding,
        )
        required = {"frac_mean", "frac_std", "lat_mean", "lat_std"}
        missing = sorted(required - set(rf_stats))
        if missing:
            raise RuntimeError(f"Missing RF whitening stats: {missing}")
        rf_whiten_stats_cpu = _serialize_stats(rf_stats)
        args.rf_whiten_stats = rf_whiten_stats_cpu
        args.rf_whiten_stats_samples_actual = stats_samples
        if is_main:
            print(
                f"[rflow] whitening mode={args.rf_whiten} stats_samples={stats_samples}"
            )
    else:
        args.rf_whiten_stats = None
        args.rf_whiten_stats_samples_actual = 0
    rf_whiten_stats = _tensorize_stats(rf_whiten_stats_cpu, device=device)

    skip_nonfinite_step = args.skip_nonfinite_step == "true"
    rf_train_noise = (
        args.rf_train_noise_type,
        args.rf_train_noise_frac,
        args.rf_train_noise_lat,
    )
    if is_main:
        print(f"[train] skip_nonfinite_step={skip_nonfinite_step}")
        if any(v > 0 for v in rf_train_noise):
            print(
                "[rflow] stochastic interpolant: "
                f"noise_type={rf_train_noise[0]} "
                f"noise_frac={rf_train_noise[1]} "
                f"noise_lat={rf_train_noise[2]}"
            )
    nonfinite_skip_count = 0

    model = FieldForgeModel(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        vz=VZ,
        type_dim=type_encoding.type_dim,
        n_freqs=args.coord_n_freqs,
        coord_embed_mode=args.coord_embed_mode,
        coord_rff_dim=args.coord_rff_dim,
        coord_rff_sigma=args.coord_rff_sigma,
        coord_pos_mode=args.coord_pos_mode,
        lattice_embed_mode=args.lattice_embed_mode,
        lattice_rff_dim=args.lattice_rff_dim,
        lattice_rff_sigma=args.lattice_rff_sigma,
        lattice_repr=args.lattice_repr,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        use_distance_bias=args.use_distance_bias,
        use_edge_bias=args.use_edge_bias,
        edge_bias_n_freqs=args.edge_bias_n_freqs,
        edge_bias_hidden_dim=args.edge_bias_hidden_dim,
        edge_bias_n_rbf=args.edge_bias_n_rbf,
        edge_bias_rbf_max=args.edge_bias_rbf_max,
        edge_bias_fusion=args.edge_bias_fusion,
        pbc_radius=args.pbc_radius,
        dist_slope_init=args.dist_slope_init,
        use_noise_gate=args.use_noise_gate,
        gem_per_layer=args.gem_per_layer,
        use_sandwich_norm=args.use_sandwich_norm,
        use_mirage_infusion=args.use_mirage_infusion,
    ).to(device)
    model.trunk.share_train_edge_features = args.share_train_edge_features
    # raw_model is the *uncompiled, unwrapped* FieldForgeModel. Keep this handle
    # for checkpoint save/load, EMA, and sampling so state_dict keys stay clean
    # (torch.compile would prefix them with "_orig_mod.", DDP with "module.").
    # torch.compile shares the same nn.Parameters, so optimizer/EMA on either
    # handle touch the same tensors.
    raw_model = model
    if args.compile:
        if is_main:
            print(f"[compile] torch.compile(mode={args.compile_mode})")
        model = torch.compile(model, mode=args.compile_mode)
    elif args.compile_blocks:
        if is_main:
            print("[compile] compiling Transformer blocks for training")
        _compile_blocks(raw_model)
    if is_distributed:
        model = _wrap_ddp(model, local_rank, bf16_compress=args.ddp_bf16_compress)
    num_params = sum(p.numel() for p in raw_model.parameters())
    if is_main:
        print(f"model parameters: {num_params}")
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(args.adamw_beta1, args.adamw_beta2),
        fused=(args.fused_adamw and device.type == "cuda"),
    )
    if is_main:
        print(
            f"[train] AdamW betas=({args.adamw_beta1}, {args.adamw_beta2}) "
            f"weight_decay={args.weight_decay} "
            f"fused={args.fused_adamw and device.type == 'cuda'}"
        )
    warmup_steps = max(0, args.lr_warmup_steps)
    max_steps = max(1, args.max_steps)
    if warmup_steps >= max_steps:
        warmup_steps = max_steps - 1

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step >= max_steps:
            return 0.0
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    ema = None
    if args.ema_decay > 0.0:
        # ema = EMA(model, decay=args.ema_decay)  # original
        ema = EMA(raw_model, decay=args.ema_decay)  # use raw_model (unwrapped from DDP)
    bf16_dtype = torch.bfloat16 if args.bf16 else None

    # Resume from checkpoint if specified
    start_step = 0
    rng_state = None
    if args.resume:
        if is_main:
            print(f"[resume] loading checkpoint from {args.resume}")
        load_model_state_compat(raw_model, source_ckpt["model_state_dict"])
        optim_state = source_ckpt["optimizer_state_dict"]
        if args.fused_adamw and device.type == "cuda":
            # load_state_dict restores the checkpoint's kernel flags. Set
            # these before loading so AdamW also places step tensors on CUDA.
            for group in optim_state["param_groups"]:
                group.update(fused=True, foreach=None)
        optimizer.load_state_dict(optim_state)
        del optim_state
        scheduler.load_state_dict(source_ckpt["scheduler_state_dict"])
        if ema is not None and "ema_state_dict" in source_ckpt:
            ema.load_state_dict(source_ckpt["ema_state_dict"])
        start_step = source_ckpt.get("step", 0)
        rng_state = source_ckpt.get("rng_state")
        if rng_state is None and is_main:
            print("[resume] warning: missing RNG state, training cannot resume reproducibly.")
        if is_main:
            print(f"[resume] resumed from step {start_step}")
    elif args.init_from:
        # Weights-only warm start (SFT / fine-tuning): load only the donor's model + EMA;
        # optimizer / scheduler / RNG keep their freshly built state and step starts from 0.
        # Mutually exclusive with --resume (validate_args is the fallback; when the CLI-side
        # auto-resume fires it clears init_from first, so "an SFT run interrupted and rerun"
        # still goes through the resume path).
        if is_main:
            print(f"[init_from] warm-start weights from {args.init_from}")
        ema, donor_step = load_warm_start(
            raw_model,
            ema,
            source_ckpt,
            ema_decay=args.ema_decay,
        )
        if is_main:
            print(
                f"[init_from] donor step {donor_step}; optimizer / LR schedule are fresh, "
                "starting from step 0"
            )

    del source_ckpt

    # data_iter must be built after resume: start_step is needed to compute the resume epoch
    # and the in-epoch offset.
    data_iter = _infinite_loader(
        loader,
        start_epoch=start_step // steps_per_epoch,
        skip_batches=start_step % steps_per_epoch,
    )

    run = init_wandb(
        project=args.wandb_project,
        name=args.wandb_name,
        config=vars(args),
        enabled=(not args.no_wandb and is_main),  # only rank 0 logs to wandb
    )
    log_metrics(
        {
            "dataset_splits/train": len(ds),
            "dataset_splits/val": len(val_ds),
            "dataset_splits/num_params": num_params,
            "dataset/name": args.dataset_name,
            "dataset/nmax": nmax,
            "dataset/metrics_reference_name": metrics_dataset_name,
            "dataset/metrics_reference_same_as_train": float(same_metrics_source),
        },
        step=0,
        enabled=(not args.no_wandb and is_main),  # only rank 0
    )

    weights = {
        "A": 0.0 if args.csp else float(args.loss_weights[0]),
        "F": float(args.loss_weights[1]),
        "Y": float(args.loss_weights[2]),
    }

    output_dir = Path(args.output_dir)
    if is_main:  # only rank 0 creates directories
        output_dir.mkdir(parents=True, exist_ok=True)
        sample_dir = output_dir / "samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed:
        dist.barrier()  # wait until rank 0 has created dirs
    sample_dir = output_dir / "samples"
    ckpt_dir = output_dir / "checkpoints"

    # Build a checkpoint dict (includes EMA when available) so saves stay consistent.
    def build_ckpt(step_value: int):
        ckpt = {
            # "model_state_dict": model.state_dict(),  # original
            "model_state_dict": raw_model.state_dict(),  # unwrap DDP for saving
            "model_args": vars(args),
            "step": step_value,
            **type_encoding_fields(type_encoding),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }
        # RNG state: without it, resume would switch to a different noise stream and data order,
        # making long training runs impossible to reproduce (--deterministic only covers "a single
        # uninterrupted run", not resumed training).
        # All ranks use the same seed and follow the same code path ⇒ the RNG streams stay in sync,
        # so saving rank 0's state represents all ranks; the CUDA state is taken from this rank's
        # current device, and on resume each rank writes it back to its own device.
        ckpt["rng_state"] = {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
            "cuda": (
                torch.cuda.get_rng_state(device)
                if torch.cuda.is_available()
                else None
            ),
        }
        if ema is not None:
            ckpt["ema_state_dict"] = ema.state_dict()
            ckpt["ema_decay"] = args.ema_decay
        return ckpt

    enable_dng_metrics = args.sample_count > 0
    novelty_ref_structs = None
    ref_stats = None
    ref_structs = []
    metrics_ref_ds = None
    metrics_val_ds = None
    if not args.csp:
        if same_metrics_source:
            metrics_ref_ds = ref_ds
            metrics_val_ds = val_ds if len(val_ds) > 0 else None
        else:
            metrics_has_split = ensure_dataset_splits(
                metrics_data_root, metrics_dataset_name
            )
            metrics_ref_ds = MP20Tokens(
                root=metrics_data_root,
                augment_translate=False,
                split="train" if metrics_has_split else "all",
                nmax=nmax,
            )
            if metrics_has_split:
                maybe_metrics_val = MP20Tokens(
                    root=metrics_data_root,
                    augment_translate=False,
                    split="val",
                    nmax=nmax,
                )
                if len(maybe_metrics_val) > 0:
                    metrics_val_ds = maybe_metrics_val

        if metrics_ref_ds is None or len(metrics_ref_ds) == 0:
            raise RuntimeError(
                "Metric reference train split is empty under " f"{metrics_data_root}."
            )

        if enable_dng_metrics:
            novelty_ref_structs = dataset_to_structures(metrics_ref_ds)

        if (
            args.sample_frequency > 0
            and metrics_ref_ds is not None
            and len(metrics_ref_ds) > 0
        ):
            ref_items = (
                metrics_ref_ds.items
                if hasattr(metrics_ref_ds, "items")
                else [metrics_ref_ds[i] for i in range(len(metrics_ref_ds))]
            )
            ref_stats = collect_structure_stats(ref_items)

        ref_struct_source = (
            metrics_val_ds
            if (metrics_val_ds is not None and len(metrics_val_ds) > 0)
            else metrics_ref_ds
        )
        if ref_struct_source is not None and len(ref_struct_source) > 0:
            ref_structs = dataset_to_structures(ref_struct_source)
            ref_path = getattr(ref_struct_source, "raw_csv", None)
            ref_split = getattr(ref_struct_source, "split", "unknown")
            if ref_path:
                print(
                    f"[eval] Reference structures will use split='{ref_split}' at {ref_path}"
                )
            else:
                print(
                    f"[eval] Reference structures will use split='{ref_split}' (path unavailable)"
                )
        else:
            print(
                "[eval] No reference structures available; reference-based metrics will be skipped."
            )
    else:
        print("[eval] CSP mode: skipping de novo evaluator/reference setup.")

    thermo_logger = None
    if args.thermo_stability_check:
        if args.thermo_ppd_mp is None or not args.thermo_ppd_mp.exists():
            raise FileNotFoundError(
                "Thermo stability requires --thermo_ppd_mp pointing to a valid PPD pickle."
            )
        thermo_cfg = _ThermoConfig(
            batch_size=max(1, int(args.thermo_stability_batch)),
            relax_steps=int(args.thermo_relax_steps),
            ppd_path=str(args.thermo_ppd_mp),
            device=str(args.thermo_stability_device),
            ehull_method=str(args.thermo_ehull_method),
            mlip=str(args.thermo_mlip),
            nequip_compile_path=str(args.nequip_compile_path),
            nequip_relax_mode=str(args.nequip_relax_mode),
            nequip_optimizer=str(args.nequip_optimizer),
            nequip_cell_filter=str(args.nequip_cell_filter),
            nequip_fmax=float(args.nequip_fmax),
            nequip_max_force_abort=float(args.nequip_max_force_abort),
        )
        thermo_logger = StabilityLogger(gamma_cfg=None, thermo_cfg=thermo_cfg)
    thermo_reference_cache: dict[tuple[str, int, str], dict[str, float]] = {}

    best_ckpt_state = BestCkptState()
    if is_main and args.best_ckpt:
        best_ckpt_state = restore_best_ckpt(ckpt_dir, args.resume, "csp" if args.csp else "dng")

    count_probs = None
    if args.atom_count_strategy == "empirical":
        count_probs = _build_count_distribution(ds, nmax=nmax)

    # Optional: report input feature stats on a random subset.
    if args.stat_samples > 0 and is_main:  # only rank 0 computes/logs stats
        stats = sample_input_stats(
            ds, sample_size=args.stat_samples, type_encoding=type_encoding
        )
        if stats:
            # Print to stdout for quick inspection.
            print("Input stats (sampled):")
            for k, v in stats.items():
                print(f"  {k}: {v.detach().cpu().numpy()}")
            # Flatten and log to wandb if enabled.
            log_payload = {}
            for k, v in stats.items():
                if v.dim() == 1:
                    # Log the full vector as one entry (avoid per-element spam).
                    log_payload[f"data_stats/{k}"] = v.detach().cpu().numpy().tolist()
                else:
                    log_payload[f"data_stats/{k}"] = float(v)
            log_metrics(log_payload, step=0, enabled=(not args.no_wandb))

    sampling_ctx = SamplingContext(
        args=args,
        model=raw_model,  # use raw_model (unwrapped from DDP)
        ema=ema,
        device=device,
        nmax=nmax,
        type_encoding=type_encoding,
        count_probs=count_probs,
        train_allowed_mask=train_allowed_mask,
        train_element_dist=train_element_dist,
        ref_stats=ref_stats,
        ref_structs=ref_structs,
        enable_evaluator_metrics=(not args.csp) and enable_dng_metrics,
        novelty_ref_structs=novelty_ref_structs,
        thermo_logger=thermo_logger,
        thermo_reference_cache=thermo_reference_cache,
        sample_dir=sample_dir,
        match_pool=match_pool,
        wandb_enabled=(not args.no_wandb and is_main),  # only rank 0 logs
    )

    # Input statistics use randperm and dataset augmentation. Restore only
    # after setup, immediately before the first batch of the resumed run.
    if rng_state is not None:
        torch.set_rng_state(rng_state["torch"].cpu().to(torch.uint8))
        np.random.set_state(rng_state["numpy"])
        random.setstate(rng_state["python"])
        cuda_state = rng_state.get("cuda")
        if cuda_state is not None and device.type == "cuda":
            torch.cuda.set_rng_state(cuda_state.cpu().to(torch.uint8), device)
        if is_main:
            print("[resume] RNG state restored (torch/cuda/numpy/python)")
            if not args.deterministic:
                print("[resume] enable --deterministic to reproduce the data stream across restarts.")

    model.train()
    progress = tqdm(range(start_step + 1, args.max_steps + 1), desc="train", dynamic_ncols=True, disable=not is_main)
    for step in progress:
        batch = next(data_iter)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        pad_mask = batch["pad_mask"].bool()
        real_mask = ~pad_mask  # True for real atoms (used by lattice num_atoms, zero_mean_frac)
        if args.use_mirage_infusion:
            # MiAd: padding positions = mirage atoms, are valid model inputs.
            mirage_mask = pad_mask
            pad_mask_for_model = torch.zeros_like(pad_mask, dtype=torch.bool)
            valid_token_mask = torch.ones_like(pad_mask, dtype=torch.bool)
        else:
            mirage_mask = None
            pad_mask_for_model = pad_mask
            valid_token_mask = real_mask

        type_clean = batch["type_clean"]
        if args.use_mirage_infusion:
            # mirage_embedding is L2-normalized inline so the parameter's free
            # norm doesn't bias decode argmax; gradient flows back through this.
            m_emb = torch.nn.functional.normalize(
                raw_model.mirage_embedding, dim=-1, eps=1e-8
            )
            type_clean[tuple(batch["mirage_indices"])] = m_emb.to(type_clean.dtype)
        frac_clean = batch["F1"]
        frac_clean_c = frac_clean - 0.5  # centered coordinates
        lat_clean = y1_to_lattice_latent(batch["Y1"], args.lattice_repr)

        t = rf_sample_t(
            bsz=batch["type_clean"].shape[0],
            device=device,
            dist=args.rf_t_dist,
            mu=args.rf_t_mu,
            sigma=args.rf_t_sigma,
        )
        clean_rf = apply_flow_whiten(
            {"type": type_clean, "frac": frac_clean_c, "lat": lat_clean},
            mode=args.rf_whiten,
            stats=rf_whiten_stats,
        )

        g_type = torch.randn_like(clean_rf["type"])
        if args.rf_frac_path == "euclidean":
            g_frac = torch.randn_like(clean_rf["frac"])
        else:
            g_frac = torch.rand_like(clean_rf["frac"]) - 0.5
        g_lat = torch.randn_like(clean_rf["lat"])

        t_type = t.view(-1, 1, 1)
        t_lat = t.view(-1, 1)

        # Mainstream RF convention: x0=noise (g_*), x1=clean. Interpolation
        # flow_interpolate(x0, x1, t) = (1-t)*x0 + t*x1, so the call signature
        # is (g_*, clean_*, t). v_target = clean - noise.
        if args.csp:
            type_t_rf = clean_rf["type"]
        else:
            type_t_rf = flow_interpolate(g_type, clean_rf["type"], t_type)
        if args.rf_frac_path == "euclidean":
            frac_t_rf = flow_interpolate(g_frac, clean_rf["frac"], t_type)
            v_target_frac = clean_rf["frac"] - g_frac
        else:
            v_target_frac = wrap_frac_delta(
                clean_rf["frac"] - g_frac,
                metric=args.rf_frac_path,
                lattice_latent=lat_clean,
                lattice_repr=args.lattice_repr,
            )
            frac_t_rf = wrap_frac_delta(g_frac + t_type * v_target_frac)
        if args.rf_zero_centroid_velocity:
            # zero-mean over real atoms only; mirage frac is random, would corrupt gauge
            v_target_frac = zero_mean_frac(v_target_frac, real_mask)
        # Keep frac_t_rf at all valid token positions (= all Nm in MiAd; real atoms otherwise).
        frac_t_rf = torch.where(
            valid_token_mask[..., None], frac_t_rf, torch.zeros_like(frac_t_rf)
        )
        lat_t_rf = flow_interpolate(g_lat, clean_rf["lat"], t_lat)

        # SB self-consistency (--rf_sb_velocity): keep the exact randn that
        # perturbs type/lat so the velocity target can be corrected below.
        # None when that channel got no training noise (-> no correction).
        sb_eps_type = None
        sb_eps_lat = None

        # Stochastic interpolant training noise. Match the inference-time
        # stochastic sampler by perturbing the RF integration coordinates
        # before undo_flow_whiten, with weak endpoints and strongest mid-time.
        if (
            args.rf_train_noise_type > 0
            or args.rf_train_noise_frac > 0
            or args.rf_train_noise_lat > 0
        ):
            # Reference step count for the per-sample noise schedule: the
            # actual RF Euler step count.
            noise_num_steps = max(1, int(args.rf_num_steps))
            noise_step_std = math.sqrt(1.0 / float(noise_num_steps))
            noise_sched = (4.0 * t * (1.0 - t)) * noise_step_std
            rm = valid_token_mask[..., None]
            if args.rf_train_noise_type > 0 and not args.csp:
                type_scale = noise_sched.view(-1, 1, 1).to(
                    device=type_t_rf.device, dtype=type_t_rf.dtype
                )
                sb_eps_type = torch.randn_like(type_t_rf)
                type_t_rf = type_t_rf + (
                    args.rf_train_noise_type
                    * type_scale
                    * sb_eps_type
                )
                type_t_rf = torch.where(rm, type_t_rf, torch.zeros_like(type_t_rf))
            if args.rf_train_noise_lat > 0:
                lat_scale = noise_sched.view(-1, 1).to(
                    device=lat_t_rf.device, dtype=lat_t_rf.dtype
                )
                sb_eps_lat = torch.randn_like(lat_t_rf)
                lat_t_rf = lat_t_rf + (
                    args.rf_train_noise_lat
                    * lat_scale
                    * sb_eps_lat
                )
            if args.rf_train_noise_frac > 0:
                frac_scale = noise_sched.view(-1, 1, 1).to(
                    device=frac_t_rf.device, dtype=frac_t_rf.dtype
                )
                frac_t_rf = frac_t_rf + (
                    args.rf_train_noise_frac
                    * frac_scale
                    * torch.randn_like(frac_t_rf)
                )
                if args.rf_frac_path != "euclidean":
                    frac_t_rf = wrap_frac_delta(frac_t_rf)
                frac_t_rf = torch.where(rm, frac_t_rf, torch.zeros_like(frac_t_rf))

        model_rf = undo_flow_whiten(
            {"type": type_t_rf, "frac": frac_t_rf, "lat": lat_t_rf},
            mode=args.rf_whiten,
            stats=rf_whiten_stats,
        )

        cs_in = None
        if args.cs_conditioning != "off" and "cs" in batch:
            cs_in = batch["cs"]

        pred = flow_forward(
            model=model,
            type_t=model_rf["type"],
            frac_t=model_rf["frac"],
            lat_t=model_rf["lat"],
            pad_mask=None if args.use_mirage_infusion else pad_mask_for_model,
            t=t,
            autocast_dtype=bf16_dtype,
            time_map=args.rf_time_map,
            cs=cs_in,
        )

        v_target = {
            "type": clean_rf["type"] - g_type,
            "frac": v_target_frac,
            "lat": clean_rf["lat"] - g_lat,
        }

        # SB self-consistency: make the injected 4t(1-t) noise a consistent
        # stochastic interpolant by adding sigma'/sigma*(x-mu) to the target
        # for the channels that were actually perturbed. type + lat only;
        # frac stays on its torus path (Gaussian bridge is ill-defined there
        # — the Brownian bridge is ill-defined on a torus). Off (default)
        # -> block skipped -> exact zero regression.
        if args.rf_sb_velocity:
            sb_nss = math.sqrt(1.0 / max(1, int(args.rf_num_steps)))
            if sb_eps_type is not None:
                v_target["type"] = v_target["type"] + torch.where(
                    valid_token_mask[..., None],
                    sb_velocity_correction(
                        args.rf_train_noise_type, sb_nss, t, sb_eps_type
                    ),
                    torch.zeros_like(sb_eps_type),
                )
            if sb_eps_lat is not None:
                v_target["lat"] = v_target["lat"] + sb_velocity_correction(
                    args.rf_train_noise_lat, sb_nss, t, sb_eps_lat
                )

        losses = compute_flow_loss(
            v_pred={"type": pred["v_type"], "frac": pred["v_frac"], "lat": pred["v_lat"]},
            v_target=v_target,
            clean_lat=lat_clean,
            pad_mask=pad_mask_for_model,
            loss_weights=weights,
            lat_t_white=lat_t_rf,
            t=t,
            lat_stats=rf_whiten_stats,
            num_atoms=real_mask.sum(dim=1).clamp_min(1.0),
            coord_loss_mode=args.coord_loss_mode,
            lattice_repr=args.lattice_repr,
            clean_frac=clean_rf["frac"],
            frac_t=frac_t_rf,
            mirage_mask=mirage_mask,
        )
        optimizer.zero_grad(set_to_none=True)
        losses["loss_total"].backward()
        total_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        # Agree on skipping before touching optimizer, scheduler or EMA. Keep the
        # vote on device until the single host decision, including under DDP.
        if skip_nonfinite_step:
            nonfinite = ~(torch.isfinite(losses["loss_total"].detach()) & torch.isfinite(total_norm))
            if is_distributed:
                dist.all_reduce(nonfinite, op=dist.ReduceOp.MAX)
        if skip_nonfinite_step and nonfinite.item():
            optimizer.zero_grad(set_to_none=True)
            nonfinite_skip_count += 1
            if is_main:
                loss_val = float(losses["loss_total"].detach().item())
                gnorm_val = float(total_norm.detach().item())
                print(
                    f"[step {step}] non-finite step skipped "
                    f"(loss={loss_val}, grad_norm={gnorm_val}, "
                    f"total_skipped={nonfinite_skip_count})"
                )
        else:
            optimizer.step()
            scheduler.step()
            if ema is not None:
                # ema.update(model)  # original
                ema.update(raw_model)  # EMA tracks raw_model, not DDP wrapper

        if step % args.log_every == 0 and is_main:
            metrics = {
                "loss/total": float(losses["loss_total"].item()),
                "loss/type": float(losses["loss_a"].item() * weights["A"]),
                "loss/coord": float(losses["loss_f"].item() * weights["F"]),
                "loss/lattice": float(losses["loss_y"].item() * weights["Y"]),
                "lr": optimizer.param_groups[0]["lr"],
                "train/grad_norm": float(total_norm.detach().item()),
            }
            metrics["rf/t_mean"] = float(t.mean().item())
            if real_mask.any():
                v_frac_err = pred["v_frac"] - v_target["frac"]
                mask_exp = real_mask[..., None].float()
                metrics["stats/coord_vel_l2"] = float(
                    ((v_frac_err ** 2) * mask_exp).sum().item()
                    / mask_exp.sum().clamp_min(1.0).item()
                )
            else:
                metrics["stats/coord_vel_l2"] = 0.0
            metrics["stats/lattice_vel_l2"] = float(
                ((pred["v_lat"] - v_target["lat"]) ** 2).mean().item()
            )
            log_metrics(metrics, step=step, enabled=(not args.no_wandb and is_main))
            progress.set_postfix(loss=f"{metrics['loss/total']:.4f}")

        periodic_save = args.ckpt_every > 0 and step % args.ckpt_every == 0
        pinned_save = step in args.extra_ckpt_steps
        if is_main and (periodic_save or pinned_save):
            ckpt_path = (
                ckpt_dir / "step_latest.pt"
                if args.ckpt_latest_only and not pinned_save
                else ckpt_dir / f"step_{step:07d}.pt"
            )
            writer.save(ckpt_path, build_ckpt(step))

        if args.val_every > 0 and step % args.val_every == 0 and has_split and is_main:
            writer.check()
            model.eval()
            val_losses = {
                "loss_total": 0.0,
                "loss_a": 0.0,
                "loss_f": 0.0,
                "loss_y": 0.0,
            }
            num = 0
            with torch.no_grad():
                for v_idx, v_batch in enumerate(val_loader):
                    if v_idx >= args.val_batches:
                        break
                    v_batch = {
                        k: v.to(device, non_blocking=True) for k, v in v_batch.items()
                    }
                    pad_v = v_batch["pad_mask"].bool()
                    real_v = ~pad_v
                    if args.use_mirage_infusion:
                        mirage_mask_v = pad_v
                        pad_v_for_model = torch.zeros_like(pad_v, dtype=torch.bool)
                        valid_token_mask_v = torch.ones_like(pad_v, dtype=torch.bool)
                    else:
                        mirage_mask_v = None
                        pad_v_for_model = pad_v
                        valid_token_mask_v = real_v
                    type_clean_v = v_batch["type_clean"]
                    if args.use_mirage_infusion:
                        m_emb_v = torch.nn.functional.normalize(
                            raw_model.mirage_embedding, dim=-1, eps=1e-8
                        )
                        type_clean_v[tuple(v_batch["mirage_indices"])] = m_emb_v.to(type_clean_v.dtype)
                    frac_clean_v = v_batch["F1"]
                    frac_clean_v_c = frac_clean_v - 0.5
                    lat_clean_v = y1_to_lattice_latent(v_batch["Y1"], args.lattice_repr)

                    t_v = rf_sample_t(
                        bsz=v_batch["type_clean"].shape[0],
                        device=device,
                        dist=args.rf_t_dist,
                        mu=args.rf_t_mu,
                        sigma=args.rf_t_sigma,
                    )
                    clean_rf_v = apply_flow_whiten(
                        {
                            "type": type_clean_v,
                            "frac": frac_clean_v_c,
                            "lat": lat_clean_v,
                        },
                        mode=args.rf_whiten,
                        stats=rf_whiten_stats,
                    )

                    g_type_v = torch.randn_like(clean_rf_v["type"])
                    if args.rf_frac_path == "euclidean":
                        g_frac_v = torch.randn_like(clean_rf_v["frac"])
                    else:
                        g_frac_v = torch.rand_like(clean_rf_v["frac"]) - 0.5
                    g_lat_v = torch.randn_like(clean_rf_v["lat"])

                    t_type_v = t_v.view(-1, 1, 1)
                    t_lat_v = t_v.view(-1, 1)

                    # Mainstream RF convention: x0=noise (g_*_v), x1=clean.
                    if args.csp:
                        type_t_v_rf = clean_rf_v["type"]
                    else:
                        type_t_v_rf = flow_interpolate(
                            g_type_v, clean_rf_v["type"], t_type_v
                        )
                    if args.rf_frac_path == "euclidean":
                        frac_t_v_rf = flow_interpolate(
                            g_frac_v, clean_rf_v["frac"], t_type_v
                        )
                        v_target_frac_v = clean_rf_v["frac"] - g_frac_v
                    else:
                        v_target_frac_v = wrap_frac_delta(
                            clean_rf_v["frac"] - g_frac_v,
                            metric=args.rf_frac_path,
                            lattice_latent=lat_clean_v,
                            lattice_repr=args.lattice_repr,
                        )
                        frac_t_v_rf = wrap_frac_delta(g_frac_v + t_type_v * v_target_frac_v)
                    if args.rf_zero_centroid_velocity:
                        v_target_frac_v = zero_mean_frac(v_target_frac_v, real_v)
                    frac_t_v_rf = torch.where(
                        valid_token_mask_v[..., None], frac_t_v_rf, torch.zeros_like(frac_t_v_rf)
                    )
                    lat_t_v_rf = flow_interpolate(g_lat_v, clean_rf_v["lat"], t_lat_v)
                    model_rf_v = undo_flow_whiten(
                        {
                            "type": type_t_v_rf,
                            "frac": frac_t_v_rf,
                            "lat": lat_t_v_rf,
                        },
                        mode=args.rf_whiten,
                        stats=rf_whiten_stats,
                    )

                    cs_in_v = (
                        v_batch["cs"]
                        if args.cs_conditioning != "off" and "cs" in v_batch
                        else None
                    )
                    pred_v = flow_forward(
                        model=raw_model,
                        type_t=model_rf_v["type"],
                        frac_t=model_rf_v["frac"],
                        lat_t=model_rf_v["lat"],
                        pad_mask=None if args.use_mirage_infusion else pad_v_for_model,
                        t=t_v,
                        autocast_dtype=bf16_dtype,
                        time_map=args.rf_time_map,
                        cs=cs_in_v,
                    )

                    v_target_v = {
                        "type": clean_rf_v["type"] - g_type_v,
                        "frac": v_target_frac_v,
                        "lat": clean_rf_v["lat"] - g_lat_v,
                    }

                    v_losses = compute_flow_loss(
                        v_pred={"type": pred_v["v_type"], "frac": pred_v["v_frac"], "lat": pred_v["v_lat"]},
                        v_target=v_target_v,
                        clean_lat=lat_clean_v,
                        pad_mask=pad_v_for_model,
                        loss_weights=weights,
                        lat_t_white=lat_t_v_rf,
                        t=t_v,
                        lat_stats=rf_whiten_stats,
                        num_atoms=real_v.sum(dim=1).clamp_min(1.0),
                        coord_loss_mode=args.coord_loss_mode,
                        lattice_repr=args.lattice_repr,
                        clean_frac=clean_rf_v["frac"],
                        frac_t=frac_t_v_rf,
                        mirage_mask=mirage_mask_v,
                    )
                    for k in val_losses:
                        if k in v_losses:
                            val_losses[k] += float(v_losses[k].item())
                    num += 1
            if num > 0:
                for k in val_losses:
                    val_losses[k] /= num
            log_metrics(
                {
                    "val/loss_total": val_losses["loss_total"],
                    "val/loss_type": val_losses["loss_a"],
                    "val/loss_coord": val_losses["loss_f"],
                    "val/loss_lattice": val_losses["loss_y"],
                },
                step=step,
                enabled=(not args.no_wandb and is_main),
            )
            progress.set_postfix(val_loss=f"{val_losses['loss_total']:.4f}")

            # Best-checkpoint fallback: track best val loss before sampling metrics are available.
            _fb = build_val_fallback_candidate(
                step=step,
                epoch=math.ceil(step / steps_per_epoch),
                mode="csp" if args.csp else "dng",
                val_loss=val_losses["loss_total"],
            )
            if _fb is not None:
                maybe_update_best_ckpt(
                    state=best_ckpt_state,
                    candidate=_fb,
                    maximize=False,
                    ckpt_dir=ckpt_dir,
                    build_ckpt_fn=build_ckpt,
                    enabled=args.best_ckpt,
                    writer=writer,
                )

            model.train()

        # barrier must be outside the is_main block so BOTH ranks reach it
        if args.val_every > 0 and step % args.val_every == 0 and has_split and is_distributed:
            dist.barrier()  # re-sync after rank-0-only val block

        do_sample = args.sample_frequency > 0 and (step % args.sample_frequency == 0)
        if do_sample and is_main:  # only rank 0 runs sampling evaluation
            base_seed = args.sample_seed + step
            was_training = model.training

            # Accumulators for best-checkpoint metric collection.
            _dng_payloads: dict[str, dict[str, float]] = {}
            _csp_payloads: dict[str, list[dict[str, Any]]] = {}

            def _run_one_sampling(
                tag: str,
                use_ema: bool,
                metrics_count: int,
                csp_source_ds=None,
                csp_source_label: str = "val",
            ) -> None:
                request = SamplingRequest(
                    tag=tag,
                    step=step,
                    base_seed=base_seed,
                    use_ema=use_ema,
                    metrics_count=metrics_count,
                    csp_source_ds=csp_source_ds,
                    csp_source_label=csp_source_label,
                )
                with maybe_use_ema(model, ema, use_ema):
                    batch = generate_sampling_batch(request, sampling_ctx)
                if args.csp:
                    outcome = evaluate_csp_sampling_batch(batch, request, sampling_ctx)
                else:
                    outcome = evaluate_dng_sampling_batch(batch, request, sampling_ctx)
                if outcome.dng_payload:
                    _dng_payloads.setdefault(tag, {}).update(outcome.dng_payload)
                for payload in outcome.csp_payloads:
                    _csp_payloads.setdefault(tag, []).append(payload)

            runs, ema_missing = _build_sampling_runs(
                do_sample=do_sample,
                sample_mode=args.sample_mode,
                ema_available=(ema is not None),
                sample_count=args.sample_count,
            )

            if ema_missing:
                print(
                    "[sample] EMA requested via --sample_mode but unavailable; using regular weights instead."
                )

            for tag, use_ema, mcount in runs:
                if args.csp:
                    _run_one_sampling(tag, use_ema, mcount, csp_source_ds=val_ds, csp_source_label="val")
                else:
                    _run_one_sampling(tag, use_ema, mcount)

            # Best-checkpoint: select primary candidate from sampling metrics.
            if args.best_ckpt and (_dng_payloads or _csp_payloads):
                _primary = select_primary_candidate_from_sampling(
                    is_csp=args.csp,
                    step=step,
                    epoch=math.ceil(step / steps_per_epoch),
                    dng_payloads=_dng_payloads if not args.csp else None,
                    csp_payloads=_csp_payloads if args.csp else None,
                    best_ckpt_selector=args.best_ckpt_selector,
                )
                if _primary is not None:
                    maybe_update_best_ckpt(
                        state=best_ckpt_state,
                        candidate=_primary,
                        maximize=True,
                        ckpt_dir=ckpt_dir,
                        build_ckpt_fn=build_ckpt,
                        enabled=True,
                        writer=writer,
                    )

            if was_training:
                model.train()

        # barrier must be outside the is_main block so BOTH ranks reach it
        if do_sample and is_distributed:
            dist.barrier()  # re-sync after rank-0-only sampling block

    if is_main:  # only rank 0 writes final checkpoint and finishes wandb
        writer.wait()
        # Reuse the epoch_latest file for the final save to avoid writing twice.
        final_epoch_path = ckpt_dir / "epoch_latest.pt"
        ckpt = build_ckpt(args.max_steps)
        ckpt["epoch"] = math.ceil(args.max_steps / steps_per_epoch)
        torch.save(ckpt, final_epoch_path)

        # Provide a compatibility link at checkpoints/final.pt without duplicating data.
        final_path = ckpt_dir / "final.pt"
        try:
            if final_path.exists() or final_path.is_symlink():
                final_path.unlink()
            os.link(final_epoch_path, final_path)
        except OSError:
            # Fallback to a symlink; if that fails, we still have epoch_latest.pt.
            try:
                if final_path.exists() or final_path.is_symlink():
                    final_path.unlink()
                os.symlink(final_epoch_path.name, final_path)
            except OSError:
                pass

        if run is not None:
            run.finish()

    if is_distributed:
        dist.destroy_process_group()  # clean up process group at the end

    return 0


if __name__ == "__main__":
    sys.exit(main())
