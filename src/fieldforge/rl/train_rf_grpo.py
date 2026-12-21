"""GRPO RL fine-tune of the RF generator toward novel + stable (Phase 1 entrypoint).

⚠ ORACLE-GUIDED (cheat-aware): the stability reward is NequIP single-point e_above_hull.
This injects the stability signal that breaks the ~0.54 frontier. Report
DFT-validated yield, not clean MSUN.

Reward (multi-objective, following the protocol of the paper arXiv 2511.07158):
    R = w_c·creativity(AMD-continuous novel∧unique)
      + w_s·(-clip(ehull,0,1))
      + w_cd·comp_diversity(element-ratio MMD leave-one-out)
      + w_sd·struct_diversity(AMD-vector MMD leave-one-out)
      + w_v·(SMACT-valid)      # cheap physics prior outside the paper
The diversity terms are the key to breaking the novel↔stable seesaw / preventing mode
collapse (paper ablation).

Loop: SDE rollout (no_grad) → decode → NequIP ehull → multi-objective reward → grouped
advantage by N → PPO-clipped policy-gradient (cached behavior logp as the ratio) + strong
KL-to-ref.

Smoke run (tiny, ~1 min on GPU):
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m fieldforge.rl.train_rf_grpo \
    --base_ckpt outputs/train_dng/dng_FF/checkpoints/final.pt \
    --nequip_compile_path 'data/mlip/nequip/*.nequip.pt2' \
    --thermo_ppd data/mp20/hull/2023-02-07-ppd-mp.pkl \
    --batch_size 8 --num_steps 10 --max_iters 2 --smoke
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fieldforge.core.models.fieldforge.model import mod1  # noqa: E402
from fieldforge.rl.grpo.checkpoint_loader import (  # noqa: E402
    build_model_with_encoding_from_ckpt,
    load_checkpoint,
)
from fieldforge.core.modules.sampler import clamp_lattice_latent  # noqa: E402
from fieldforge.rl.grpo.grpo_sampler import (  # noqa: E402
    sde_rollout, recompute_trajectory_logprob, transition_kl, subset_logp_from_cache,
    subset_per_step_logp_old,
    recompute_per_step_logp_with_channels, subset_per_step_channel_logp_old,
)
from fieldforge.rl.grpo.grpo_loss import group_advantages, grpo_loss, grpo_loss_per_step  # noqa: E402
from fieldforge.rl.grpo.grpo_modules import (  # noqa: E402
    build_channel_protected_param_groups,
    capture_parameter_snapshot,
    multi_anchor_transition_kl,
    parameter_delta_metrics,
    shrinkage_group_advantages,
)
from fieldforge.rl.grpo.grpo_reward import (  # noqa: E402
    compute_rewards, standardize_reference_amd, build_reduced_set, sanitize_ehull,
    anneal_tau, apply_deep_relax,
    build_structure_matcher_index, novel_unique_components,
)
from fieldforge.rl.grpo.grpo_reward_lemat import compute_lemat_rewards  # noqa: E402
from fieldforge.rl.grpo.element_coverage_reward import (  # noqa: E402
    ElementCoverageEMA,
    adaptive_constraint_scale,
    audit_presence_distribution,
    sample_atom_distribution,
    sample_presence_distribution,
    token_atom_distribution,
    token_presence_distribution,
)
from fieldforge.rl.grpo.grpo_repro import (  # noqa: E402
    TRAINING_STATE_VERSION,
    atomic_torch_save,
    capture_rng_state,
    collect_execution_provenance,
    model_fingerprint,
    numpy_fingerprint,
    provenance_identity,
    restore_rng_state,
    sha256_file,
    tensor_fingerprint,
    validate_resume_args,
)
from fieldforge.rl.grpo.grpo_checkpointing import OnlineCheckpointManager  # noqa: E402
from fieldforge.rl.grpo.outer_lr_scheduler import OuterLRScheduler  # noqa: E402
from fieldforge.rl.grpo.grpo_structure_guard import (  # noqa: E402
    StructureGuardConfig,
    check_structure_for_relaxation,
    summarize_guard_results,
)
from fieldforge.core.datasets.lattice_repr import lattice_latent_to_y1  # noqa: E402
from fieldforge.core.common.checkpoint import type_encoding_fields  # noqa: E402
from fieldforge.core.models.fieldforge.type_encoding import TypeEncoding  # noqa: E402
from fieldforge.core.datasets.mp20_tokens import MP20Tokens, tokens_to_structure  # noqa: E402
from fieldforge.core.datasets.statistics import compute_allowed_elements, ensure_dataset_splits  # noqa: E402
from fieldforge.rl.utils.run_heartbeat import RunHeartbeat  # noqa: E402
from fieldforge.core.common.seeding import seed_everything  # noqa: E402
from fieldforge.core.calculate.hull import (  # noqa: E402
    StabilityLogger,
    compute_e_above_hull_mp2020_like,
)


# --------------------------------------------------------------------------- #
# NequIP single-point stability reward backend
# --------------------------------------------------------------------------- #
# Source files whose hashes identify a run for resume / provenance checks: the
# GRPO code itself plus every fieldforge.core piece it executes (model, flow,
# sampling, data, thermodynamics). Resolved through the import system so the
# list can never point at files that do not exist.
PROVENANCE_MODULES = (
    "fieldforge.rl.train_rf_grpo",
    "fieldforge.rl.grpo.checkpoint_loader",
    "fieldforge.rl.grpo.element_coverage_reward",
    "fieldforge.rl.grpo.grpo_amd",
    "fieldforge.rl.grpo.grpo_checkpointing",
    "fieldforge.rl.grpo.grpo_diversity",
    "fieldforge.rl.grpo.grpo_loss",
    "fieldforge.rl.grpo.grpo_modules",
    "fieldforge.rl.grpo.grpo_repro",
    "fieldforge.rl.grpo.grpo_reward",
    "fieldforge.rl.grpo.grpo_reward_lemat",
    "fieldforge.rl.grpo.grpo_sampler",
    "fieldforge.rl.grpo.grpo_structure_guard",
    "fieldforge.rl.grpo.outer_lr_scheduler",
    "fieldforge.rl.utils.run_heartbeat",
    "fieldforge.core.calculate.hull",
    "fieldforge.core.calculate.nequip",
    "fieldforge.core.calculate.relax",
    "fieldforge.core.common.checkpoint",
    "fieldforge.core.common.seeding",
    "fieldforge.core.datasets.lattice_repr",
    "fieldforge.core.datasets.mp20_tokens",
    "fieldforge.core.datasets.preprocessing_utils",
    "fieldforge.core.datasets.statistics",
    "fieldforge.core.metrics.crystal",
    "fieldforge.core.models.fieldforge.embeddings",
    "fieldforge.core.models.fieldforge.gem",
    "fieldforge.core.models.fieldforge.heads",
    "fieldforge.core.models.fieldforge.model",
    "fieldforge.core.models.fieldforge.trunk",
    "fieldforge.core.models.fieldforge.type_encoding",
    "fieldforge.core.modules.flow",
    "fieldforge.core.modules.sampler",
)


def provenance_source_files() -> tuple[Path, ...]:
    """Absolute paths of PROVENANCE_MODULES, resolved via importlib."""
    return tuple(
        Path(importlib.import_module(name).__file__).resolve()
        for name in PROVENANCE_MODULES
    )


def make_stability_logger(nequip_path: str, ppd: str, relax_mode: str = "batch",
                          device: str = "cuda"):
    # frechet cell filter so the reward relaxation can adjust the cell → ehull
    # reflects the *composition's* stability, not "the raw sample isn't relaxed".
    ns = SimpleNamespace(
        gamma_phonon_check=False, thermo_stability_check=True,
        thermo_ppd_mp=ppd, thermo_stability_device=device, thermo_stability_batch=32,
        thermo_relax_steps=0, thermo_mlip="nequip", thermo_ehull_method="mp2020_like",
        nequip_compile_path=nequip_path, nequip_relax_mode=relax_mode,
        nequip_optimizer="FIRE", nequip_cell_filter="frechet", nequip_fmax=0.01,
        nequip_max_force_abort=1e6,
    )
    return StabilityLogger.from_args(ns)


def _min_interatomic_dist(struct) -> float:
    """Min pairwise distance (PBC min-image). Degenerate (overlapping-atom) samples
    from the noisy SDE hang/crash NequIP relaxation → guard them out (→ nan = penalty).
    """
    try:
        n = len(struct)
        if n < 2:
            return 1e9
        dm = struct.distance_matrix  # includes PBC min-image
        iu = np.triu_indices(n, k=1)
        return float(dm[iu].min())
    except Exception:
        return 0.0  # unparseable → treat as degenerate


def _ehull_from_relaxation(
    logger,
    r,
    guard_config: StructureGuardConfig | None = None,
):
    try:
        # Reject post-relaxation cell collapse before its energy can affect reward.
        fs = r["final_structure"]
        if not check_structure_for_relaxation(fs, guard_config).accepted:
            return float("nan")
        e_total = float(r["trajectory"].energies[-1])
        e_val, fail = compute_e_above_hull_mp2020_like(
            logger._thermo_ppd, fs, e_total,
            mp2020_compat=logger._thermo_mp2020_compat,
        )
        return float("nan") if (fail is not None or e_val is None) else float(e_val)
    except Exception:
        return float("nan")


def reward_ehull(
    logger,
    struct,
    relax_steps: int,
    guard_config: StructureGuardConfig | None = None,
):
    """Single generated structure → e_above_hull after `relax_steps` NequIP steps.

    relax_steps=0 (single point) on raw RF samples is dominated by "not relaxed"
    (ehull~1 for everything → no stability gradient). A light relax (~30-50) lets
    the reward reflect the composition's true ehull (the policy is credited for
    generating structures that *relax to* stable, which is what we want).
    """
    cfg = guard_config or StructureGuardConfig()
    if not check_structure_for_relaxation(struct, cfg).accepted:
        return float("nan")
    try:
        r = logger._thermo_relaxer.relax(struct, steps=relax_steps, verbose=False)
        return _ehull_from_relaxation(logger, r, cfg)
    except Exception:
        return float("nan")


def _ehull_and_final_structure(
    logger,
    relaxation,
    guard_config: StructureGuardConfig | None = None,
):
    ehull = _ehull_from_relaxation(logger, relaxation, guard_config)
    final_structure = relaxation.get("final_structure")
    if not np.isfinite(ehull):
        final_structure = None
    return ehull, final_structure


def reward_ehull_with_structure(
    logger,
    struct,
    relax_steps: int,
    guard_config: StructureGuardConfig | None = None,
):
    """Sequential relaxation returning the structure used for the E-hull score."""
    cfg = guard_config or StructureGuardConfig()
    if not check_structure_for_relaxation(struct, cfg).accepted:
        return float("nan"), None
    try:
        relaxation = logger._thermo_relaxer.relax(
            struct, steps=relax_steps, verbose=False
        )
        return _ehull_and_final_structure(logger, relaxation, cfg)
    except Exception:
        return float("nan"), None


def reward_ehull_batch(
    logger,
    structures,
    relax_steps: int,
    min_dist: float = 0.5,
    *,
    return_structures: bool = False,
    guard_config: StructureGuardConfig | None = None,
    guard_diagnostics: dict[str, object] | None = None,
    heartbeat: RunHeartbeat | None = None,
    heartbeat_stage: str = "relax",
):
    """Batched NequIP relax for the whole reward batch (much faster than per-struct).

    Numerically unsafe structures are skipped with E-hull=NaN and never enter
    NequIP. On an explicit batch exception, valid candidates fall back to
    one-at-a-time relaxation.
    """
    cfg = guard_config or StructureGuardConfig(
        min_interatomic_distance=min_dist,
    )
    n = len(structures)
    out = np.full(n, np.nan, dtype=np.float32)
    relaxed_structures = [None] * n
    guard_results = [check_structure_for_relaxation(s, cfg) for s in structures]
    guard_summary = summarize_guard_results(guard_results)
    if guard_diagnostics is not None:
        guard_diagnostics.clear()
        guard_diagnostics.update(guard_summary)
    idx = [i for i, result in enumerate(guard_results) if result.accepted]
    valid = [structures[i] for i in idx]
    if heartbeat is not None:
        heartbeat.emit(f"{heartbeat_stage}_guard", **guard_summary)
    if not valid:
        return (out, relaxed_structures) if return_structures else out
    if heartbeat is not None:
        heartbeat.emit(
            f"{heartbeat_stage}_batch_start",
            structures=len(valid),
            relax_steps=relax_steps,
        )
    try:
        relaxations = logger._thermo_batch_relaxer.relax_many(
            valid, steps=relax_steps, verbose=False)
        if len(relaxations) != len(valid):
            raise RuntimeError("batched relax count mismatch")
        for k, i in enumerate(idx):
            out[i], relaxed_structures[i] = _ehull_and_final_structure(
                logger, relaxations[k], cfg
            )
    except Exception:
        if heartbeat is not None:
            heartbeat.emit(
                f"{heartbeat_stage}_serial_fallback",
                structures=len(idx),
                relax_steps=relax_steps,
            )
        for ordinal, i in enumerate(idx):
            if heartbeat is not None:
                heartbeat.emit(
                    f"{heartbeat_stage}_serial_progress",
                    completed=ordinal,
                    total=len(idx),
                    sample_index=i,
                )
            try:
                r = logger._thermo_batch_relaxer.relax_many(
                    [structures[i]], steps=relax_steps, verbose=False)
                out[i], relaxed_structures[i] = _ehull_and_final_structure(
                    logger, r[0], cfg
                )
            except Exception:
                out[i] = float("nan")
                relaxed_structures[i] = None
    if heartbeat is not None:
        heartbeat.emit(
            f"{heartbeat_stage}_done",
            finite=int(np.isfinite(out).sum()),
            total=n,
        )
    return (out, relaxed_structures) if return_structures else out


def apply_deep_relax_with_structures(
    ehull,
    coarse_structures,
    original_structures,
    *,
    deep_steps: int,
    cutoff: float,
    relax_fn,
):
    """Replace E-hull and its aligned final structure for deep-relaxed candidates."""
    out_ehull = np.asarray(ehull, dtype=np.float32).copy()
    out_structures = list(coarse_structures)
    candidate_indices = np.flatnonzero(
        np.isfinite(out_ehull) & (out_ehull <= float(cutoff))
    )
    if int(deep_steps) <= 0 or candidate_indices.size == 0:
        return out_ehull, out_structures

    subset = [original_structures[int(i)] for i in candidate_indices]
    deep_ehull, deep_structures = relax_fn(subset, int(deep_steps))
    deep_ehull = np.asarray(deep_ehull, dtype=np.float32)
    if deep_ehull.shape != (candidate_indices.size,):
        raise ValueError("deep relaxation E-hull count mismatch")
    if len(deep_structures) != candidate_indices.size:
        raise ValueError("deep relaxation structure count mismatch")
    for local_index, batch_index in enumerate(candidate_indices):
        out_ehull[int(batch_index)] = deep_ehull[local_index]
        out_structures[int(batch_index)] = deep_structures[local_index]
    return out_ehull, out_structures


def load_global_anchor_model(
    checkpoint_path: str,
    *,
    device: torch.device,
    sample_mode: str,
    expected_encoding: TypeEncoding,
):
    """Load an immutable external anchor and verify its output contract."""
    checkpoint = load_checkpoint(checkpoint_path)
    model, _, encoding = build_model_with_encoding_from_ckpt(
        ckpt=checkpoint,
        device=device,
        sample_mode=sample_mode,
        require_ema=True,
        eval_mode=True,
    )
    if encoding.name != expected_encoding.name or not torch.equal(
        encoding.snap_table, expected_encoding.snap_table
    ):
        raise ValueError("Global anchor and policy use different element codebooks.")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def loss_supports_backward(loss: torch.Tensor) -> bool:
    """Return false for all-zero transition subsets with no autograd graph."""
    return bool(loss.requires_grad)


# --------------------------------------------------------------------------- #
# decode: continuous model-space sample → pymatgen Structures
# --------------------------------------------------------------------------- #
def decode_to_structures(final, *, type_encoding, mirage_emb, allowed_mask,
                         lattice_repr, use_mirage, base_pad_mask):
    type_logits = final["type"].detach().cpu()
    if use_mirage:
        atom_idx = type_encoding.decode_logits_with_mirage(
            type_logits=type_logits, mirage_embedding=mirage_emb, allowed_mask=allowed_mask,
        )
        pad = atom_idx == 0
    else:
        pad = base_pad_mask.detach().cpu()
        atom_idx = type_encoding.decode_logits_to_A0(
            type_logits=type_logits, pad_mask=pad, allowed_mask=allowed_mask,
        )
    real = ~pad
    atom_idx = torch.where(real, atom_idx, torch.zeros_like(atom_idx))
    frac = mod1(final["frac"].detach().cpu() + 0.5).clamp(0.0, 1.0)
    frac = torch.where(real[..., None], frac, torch.zeros_like(frac))
    lat_latent = clamp_lattice_latent(final["lat"].detach().cpu(), lattice_repr)
    Y1 = clamp_lattice_latent(lattice_latent_to_y1(lat_latent, lattice_repr), "y1")

    structs = []
    for i in range(atom_idx.shape[0]):
        try:
            s = tokens_to_structure({
                "A0": atom_idx[i], "F1": frac[i], "Y1": Y1[i], "pad_mask": pad[i],
            })
        except Exception:
            s = None
        structs.append(s)
    return structs


def select_grad_step_subset(
    T: int,
    k: int,
    *,
    strategy: str = "random",
    late_frac: float = 0.5,
    rotation: int = 0,
) -> list[int]:
    """Choose SDE steps for log-prob recomputation/backprop."""
    if T <= 0:
        return []
    k = min(max(int(k), 0), int(T))
    if k <= 0:
        return []
    if k >= T:
        return list(range(T))
    if strategy == "random":
        return sorted(random.sample(range(T), k=k))
    if strategy == "early":
        return list(range(k))
    if strategy == "late":
        return list(range(T - k, T))
    if strategy == "stratified":
        return sorted({int(round(x)) for x in np.linspace(0, T - 1, num=k)})
    if strategy == "rotating_stratified":
        # Rotate interleaved strata across outer iterations.  The common
        # long-horizon setting T=50, k=25 therefore alternates even and odd
        # steps, covering the complete trajectory every two iterations while
        # keeping the same per-update memory footprint.
        if T % k == 0:
            stride = T // k
            offset = int(rotation) % stride
            return list(range(offset, T, stride))
        # Generic fallback for non-divisible shapes: rotate an evenly spaced
        # base set.  Every call still contains k unique, trajectory-wide steps.
        base = [int(math.floor(i * T / k)) for i in range(k)]
        return sorted({(idx + int(rotation)) % T for idx in base})
    if strategy == "late_random":
        frac = min(max(float(late_frac), 1e-6), 1.0)
        start = max(0, T - int(math.ceil(frac * T)))
        pool = list(range(start, T))
        if len(pool) <= k:
            return pool
        return sorted(random.sample(pool, k=k))
    raise ValueError(f"unknown grad step strategy: {strategy}")


def _optimizer_metrics(metrics):
    """Transfer detached scalar diagnostics together before the KL stop checks."""
    fields = [
        (group, key)
        for group in (metrics, *metrics["channels"].values())
        for key, value in group.items()
        if torch.is_tensor(value)
    ]
    scalars = torch.stack([group[key].detach() for group, key in fields]).tolist()
    for (group, key), value in zip(fields, scalars):
        group[key] = value
    return metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_ckpt", required=True)
    p.add_argument("--reuse_policy_forward", action="store_true",
                   help="Reuse per-step transition means for local KL (zero dropout only).")
    p.add_argument("--compile_blocks", action="store_true",
                   help="Compile Transformer blocks for rollout, reference and policy updates.")
    p.add_argument("--fused_adamw", action="store_true", help="Use fused AdamW on CUDA.")
    p.add_argument(
        "--base_sample_mode",
        choices=["regular", "ema"],
        default="regular",
        help="Which weights to load from --base_ckpt for both policy init and KL ref.",
    )
    p.add_argument("--seed", type=int, default=0,
                   help="Training RNG seed for rollout noise and GRPO step subsampling.")
    p.add_argument("--data_root", default="data/mp20")
    p.add_argument("--dataset_name", default="mp20")
    p.add_argument("--nequip_compile_path", default="data/mlip/nequip/*.nequip.pt2")
    p.add_argument("--thermo_ppd", default="data/mp20/hull/2023-02-07-ppd-mp.pkl")
    p.add_argument("--output_dir", default="outputs/rl/grpo")
    # GRPO / sampling
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument("--reward_relax_steps", type=int, default=30,
                   help="NequIP relax steps for the stability reward (0=single point).")
    p.add_argument("--reward_relax_mode", choices=["batch", "sequential"], default="batch",
                   help="batch = relax whole reward batch at once (faster).")
    p.add_argument("--reward_min_dist", type=float, default=0.5,
                   help="min interatomic distance (Å); below → skip relax, ehull=nan "
                        "(guards against NequIP hang on overlapping-atom samples).")
    p.add_argument("--reward_guard_min_volume", type=float, default=1.0e-3,
                   help="pre/post-MLIP numerical guard: minimum cell volume (Å^3).")
    p.add_argument("--reward_guard_min_volume_per_atom", type=float, default=1.0e-3,
                   help="pre/post-MLIP numerical guard: minimum volume per atom (Å^3).")
    p.add_argument("--reward_guard_min_singular_value", type=float, default=1.0e-3,
                   help="pre/post-MLIP numerical guard: minimum lattice singular value (Å).")
    p.add_argument("--reward_guard_max_condition_number", type=float, default=1.0e6,
                   help="pre/post-MLIP numerical guard: maximum lattice condition number.")
    p.add_argument("--reward_guard_min_normalized_gram_det", type=float, default=1.0e-8,
                   help="pre/post-MLIP numerical guard: minimum determinant of the "
                        "unit-vector Gram matrix.")
    p.add_argument("--reward_ehull_floor", type=float, default=-0.5,
                   help="anti-hack: ehull < floor is judged garbage (degenerate geometry "
                        "fooling the MLFF) → nan failure. Real ehull is rarely < -0.1; "
                        "-0.5 only kills garbage.")
    p.add_argument("--reward_stab_clip_hi", type=float, default=1.0,
                   help="stability=-clip(ehull,lo,hi). hi=1 (paper) saturates at ehull>1 → "
                        "zero gradient; after relaxation ehull is often >1, so set 3 to give "
                        "that range a gradient too (fixes the policy drifting away).")
    p.add_argument("--reward_stab_clip_lo", type=float, default=0.0,
                   help="stability clip lower bound. 0 (original) saturates at ehull<0 → no "
                        "gradient pushes onto the hull → SUN=0; set -0.5 so ehull<0 also "
                        "earns positive reward → rescues SUN.")
    p.add_argument("--w_stable", type=float, default=0.0,
                   help="crisp stable bonus (ehull≤0 = truly on the hull). Rescues SUN: >0 "
                        "pushes the target from ≤0.1 to ≤0.")
    p.add_argument("--w_near_hull_topk", type=float, default=0.0,
                   help="batch-relative reward for lowest-Ehull finite samples.")
    p.add_argument("--near_hull_topk_frac", type=float, default=0.2,
                   help="fraction of finite samples receiving --w_near_hull_topk.")
    p.add_argument("--w_stable_boundary", type=float, default=0.0,
                   help="dense boundary reward around ehull=0; targets near-stable samples.")
    p.add_argument("--stable_boundary_margin", type=float, default=0.03,
                   help="upper positive ehull margin for --w_stable_boundary.")
    p.add_argument("--w_stable_cvar", type=float, default=0.0,
                   help="CVaR-style reward on the low-Ehull tail of each batch.")
    p.add_argument("--stable_cvar_frac", type=float, default=0.35,
                   help="fraction of finite batch receiving --w_stable_cvar.")
    p.add_argument("--stable_cvar_margin", type=float, default=0.10,
                   help="ehull scale for --w_stable_cvar dense score.")
    # v27: threshold annealing + two-stage relaxation + multiplicative gate + KL circuit breaker
    p.add_argument("--reward_meta_tau_start", type=float, default=0.1,
                   help="metastable bonus threshold τ start value (=0.1 is the original behavior).")
    p.add_argument("--reward_meta_tau_end", type=float, default=0.1,
                   help="τ end value. Curriculum to rescue SUN: 0.1→~0.02 moves the whole "
                        "population toward the hull, sidestepping the high variance of the "
                        "crisp stable bonus being sparse at cold start.")
    p.add_argument("--reward_meta_tau_anneal_iters", type=int, default=0,
                   help="number of iterations for the linear τ anneal (then hold end). "
                        "0=off (constant start).")
    p.add_argument("--reward_soft_meta_margin", type=float, default=0.2,
                   help="soft metastable reward decays linearly from tau to this ehull. "
                        "For MSUN runs, this gives near-miss samples signal without "
                        "pushing below ehull=0.")
    p.add_argument("--reward_relax_deep_steps", type=int, default=0,
                   help="two-stage relaxation: candidates with ehull<=cutoff after the coarse "
                        "relaxation are relaxed N more steps and the deep value overwrites. "
                        "Fixes the relax5 (reward) vs relax200 (eval) depth gap at the hard "
                        "≤0 line + closes the v23-style garbage negative-ehull hack. 0=off.")
    p.add_argument("--reward_relax_deep_cutoff", type=float, default=0.15,
                   help="ehull upper bound for entering deep relaxation (slightly above 0.1 "
                        "to catch boundary candidates).")
    p.add_argument(
        "--reward_backend",
        choices=["standard", "lemat"],
        default="standard",
        help="standard preserves the historical reward path; lemat enables the "
             "relaxed-structure aligned AMD reward.",
    )
    p.add_argument(
        "--lemat_reward_mode",
        choices=[
            "continuous_aligned_msun",
            "exact_msun_product",
            "tail_exact_msun",
            "valid_tail_exact_msun",
            "dual_mlip_consensus",
            "reference_repulsion_novelty",
            "sparse_oracle_msun",
            "curriculum_exact_msun",
        ],
        default="continuous_aligned_msun",
    )
    p.add_argument("--lemat_novelty_scale", type=float, default=0.25)
    p.add_argument("--lemat_unique_scale", type=float, default=0.10)
    p.add_argument(
        "--lemat_novelty_scope",
        choices=["composition", "global"],
        default="composition",
    )
    p.add_argument(
        "--lemat_unique_scope",
        choices=["composition", "global"],
        default="composition",
    )
    p.add_argument("--w_lemat_aligned_product", type=float, default=6.0)
    p.add_argument("--w_lemat_soft_meta", type=float, default=3.0)
    p.add_argument("--w_lemat_unique", type=float, default=2.0)
    p.add_argument("--w_lemat_novelty", type=float, default=0.5)
    p.add_argument("--nu_gate_bonus", action="store_true",
                   help="multiplicative gate: crisp bonus (metastable/stable) × 1[novel∧unique]. "
                        "Removes the additive optimum of 'sacrifice unique to farm metastable' "
                        "(v22 unique↓).")
    p.add_argument("--nu_gate_compv", action="store_true",
                   help="also multiply the gate by SMACT validity (requires --nu_gate_bonus). "
                        "Closes the v27 it150 comp_val slide (trading composition validity "
                        "for metastable pays off).")
    p.add_argument("--nu_amd_uniqueness", action="store_true",
                   help="NU-gate uniqueness uses the AMD geometric fingerprint instead of the "
                        "rounded-lattice proxy (v29). Closes the v28 collapse loophole (the "
                        "policy exploited 'rounded abc differs → judged unique, yet "
                        "geometrically identical').")
    p.add_argument("--nu_amd_tol", type=float, default=0.1,
                   help="Chebyshev distance threshold for AMD uniqueness; <tol within the "
                        "same composition is judged a duplicate.")
    p.add_argument("--kl_skip_threshold", type=float, default=0.0,
                   help="KL circuit breaker: skip the opt.step whenever a single update's "
                        "transition KL exceeds the threshold (KL spiked to 21 before the v23 "
                        "collapse, normal ~0.3-1.4; 5.0 recommended). 0=off.")
    p.add_argument("--eta", type=float, default=0.5)
    p.add_argument("--eta_type", type=float, default=None,
                   help="type-channel diffusion eta; defaults to --eta")
    p.add_argument("--eta_frac", type=float, default=None,
                   help="fractional-coordinate diffusion eta; defaults to --eta")
    p.add_argument("--eta_lat", type=float, default=None,
                   help="lattice-channel diffusion eta; defaults to --eta")
    p.add_argument(
        "--frac_logprob_mode",
        choices=["legacy_euclidean", "minimum_image"],
        default="minimum_image",
        help="fractional transition residual used by behavior cache and policy "
             "recompute; minimum_image is corrected, legacy_euclidean is only "
             "for controlled reproduction/A-B",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument(
        "--outer_lr_schedule",
        choices=["constant", "staged", "linear_peak", "kl_adaptive"],
        default="constant",
        help="learning-rate schedule stepped once per outer GRPO iteration",
    )
    p.add_argument("--lr_stage_boundaries", default="200,250")
    p.add_argument("--lr_stage_values", default="1e-4,3e-5,1e-5")
    p.add_argument("--lr_peak", type=float, default=1e-4)
    p.add_argument("--lr_peak_iter", type=int, default=210)
    p.add_argument("--lr_end", type=float, default=1e-5)
    p.add_argument("--lr_adaptive_min", type=float, default=1e-5)
    p.add_argument("--lr_adaptive_max", type=float, default=1e-4)
    p.add_argument("--lr_adaptive_late_cap", type=float, default=3e-5)
    p.add_argument("--lr_adaptive_late_iter", type=int, default=250)
    p.add_argument("--lr_adaptive_cooldown", type=int, default=10)
    p.add_argument("--clip_eps", type=float, default=0.01)   # paper: ε=1e-2
    p.add_argument("--kl_coef", type=float, default=1.0)     # paper: β=1.0, strong KL
    p.add_argument("--kl_coef_type", type=float, default=-1.0,
                   help="type-channel local KL coefficient; -1 uses --kl_coef")
    p.add_argument("--kl_coef_frac", type=float, default=-1.0,
                   help="fractional-coordinate local KL coefficient; -1 uses --kl_coef")
    p.add_argument("--kl_coef_lat", type=float, default=-1.0,
                   help="lattice local KL coefficient; -1 uses --kl_coef")
    p.add_argument(
        "--global_anchor_kl_coef",
        type=float,
        default=0.0,
        help="KL coefficient for an immutable base-policy anchor. 0 disables "
             "the additional model and preserves single-local-reference behavior.",
    )
    p.add_argument(
        "--global_anchor_ckpt",
        default="",
        help="Optional immutable anchor checkpoint. When omitted, the global "
             "anchor remains a copy of the policy initialization for backward "
             "compatibility.",
    )
    p.add_argument("--ref_refresh_every", type=int, default=0,
                   help="refresh frozen KL ref from current policy every N iters. "
                        "0 keeps the original base ref fixed.")
    p.add_argument("--inner_epochs", type=int, default=2)    # off-policy reuse, so PPO takes effect
    p.add_argument("--behavior_kl_target", type=float, default=0.0,
                   help="early-stop remaining PPO inner epochs when the per-step "
                        "k3 estimate KL(behavior||policy) exceeds this value; 0=off")
    p.add_argument("--amd_k", type=int, default=100)
    p.add_argument("--ref_subsample", type=int, default=0,
                   help="random subsample cap for the reference set (novelty/diversity); "
                        "0=full set. Must be set for Alex-MP-20 (540k entries, e.g. 30000) "
                        "or the AMD precomputation cannot run.")
    p.add_argument("--grad_steps", type=int, default=8,
                   help="# of randomly-subsampled SDE steps to backprop through "
                        "(DDPO-style; caps grad memory ~ grad_steps/num_steps). "
                        "Set >=num_steps for full-trajectory backprop (Codex plan-4 "
                        "estimator comparison).")
    p.add_argument("--grad_step_strategy",
                   choices=["random", "early", "late", "stratified",
                            "rotating_stratified", "late_random"],
                   default="random",
                   help="which SDE steps to backprop through. rotating_stratified "
                        "changes the interleaved stratum once per outer iter.")
    p.add_argument("--grad_step_late_frac", type=float, default=0.5,
                   help="fraction of the trajectory used as the pool for late_random.")
    p.add_argument(
        "--advantage_grouping",
        choices=["natoms", "natoms_shrinkage", "batch"],
        default="natoms",
                   help="GRPO advantage grouping: natoms=group by decoded atom count "
                        "(original; small groups of ~4 samples have a noisy std + failed "
                        "structures land in the N=0 group and take no negative advantage); "
                        "batch=whole batch as one group (Codex review plan 4, whole-batch "
                        "advantage, fixes grouping degeneration); natoms_shrinkage=group by N "
                        "but shrink small-group statistics toward the whole batch.")
    p.add_argument(
        "--advantage_shrinkage_prior",
        type=float,
        default=8.0,
        help="global pseudo-count for natoms_shrinkage; ignored by other modes",
    )
    p.add_argument(
        "--geometry_lr_scale",
        type=float,
        default=1.0,
        help="LR multiplier for coordinate/lattice/GEM parameters. 1 preserves "
             "the original single optimizer group; 0 freezes them via zero LR.",
    )
    p.add_argument("--normalize_logp", choices=["true", "false"], default="true",
                   help="[only effective with --logp_mode trajectory] whether to normalize "
                        "logp per dimension by the active scalar count (total/count). "
                        "true=original (per-dim mean, but it turns the ratio into a "
                        "geometric-mean ratio, strangles the gradient by 1/count and "
                        "mismatches clip ε, Codex bug #1); false=summed trajectory logprob "
                        "(true policy gradient, Codex plan 2). false must be paired with "
                        "--inner_epochs 1 to prevent exp overflow.")
    p.add_argument("--logp_mode", choices=["trajectory", "per_step"], default="per_step",
                   help="PPO logp protocol. per_step=DDPO/FlowGRPO per-step importance ratio "
                        "(default): the ratio is taken at a single step (only ~D_i dims inside "
                        "the exponent) → no explosion; the gradient has no 1/count → not "
                        "strangled; fixes the normalize true (strangled, v30) / false "
                        "(explodes, v31) extremes and is decoupled from --normalize_logp. "
                        "With inner_epochs=1 it degenerates to REINFORCE+group baseline "
                        "(honest starting point). trajectory=old trajectory-level single-scalar "
                        "ratio (pair with --normalize_logp; for comparison only).")
    p.add_argument("--reward_standardize", choices=["true", "false"], default="false",
                   help="z-score each reward component before applying its weight (fixes "
                        "variance-domination: under whole-batch advantage the gradient is "
                        "dominated by the highest-*variance* component rather than the "
                        "highest-*weight* one → even w_stability cannot move the low-variance "
                        "stability, v30/v32/v33 empirically). true makes the weights genuinely "
                        "control the gradient influence. Default false = zero regression.")
    p.add_argument(
        "--w_element_coverage",
        type=float,
        default=0.0,
        help="candidate-level marginal JS reward toward a fixed element-presence target",
    )
    p.add_argument(
        "--element_coverage_ema_decay",
        type=float,
        default=0.95,
        help="cross-batch generated element-distribution EMA decay",
    )
    p.add_argument(
        "--element_coverage_reward_scale",
        type=float,
        default=1.0,
        help="fixed scale applied before clipping marginal JS scores to [-1,1]",
    )
    p.add_argument(
        "--element_coverage_mode",
        choices=["presence", "atom", "both"],
        default="presence",
        help="distribution used by the cross-batch reward",
    )
    p.add_argument(
        "--element_coverage_target",
        choices=["dataset", "base"],
        default="dataset",
        help="fixed chemistry target: training dataset or saved base samples",
    )
    p.add_argument(
        "--element_coverage_adaptive",
        choices=["true", "false"],
        default="false",
        help="ramp the element reward from zero to its configured weight as Top4 drifts",
    )
    p.add_argument("--element_coverage_js_coef", type=float, default=1.0)
    p.add_argument("--element_coverage_top1_coef", type=float, default=0.0)
    p.add_argument("--element_coverage_top4_coef", type=float, default=0.0)
    p.add_argument(
        "--element_coverage_quality_gate",
        choices=["none", "mix", "metastable"],
        default="none",
        help="gate candidate element credit by soft metastability",
    )
    p.add_argument(
        "--element_coverage_init_audit",
        default="",
        help="element audit JSON used to initialize the generated-distribution EMA",
    )
    p.add_argument(
        "--element_coverage_init_samples",
        default="",
        help="saved raw-base samples used for exact structure-normalized EMA initialization",
    )
    p.add_argument(
        "--element_coverage_init_label",
        default="raw-v646-regular",
        help="row label selected from --element_coverage_init_audit",
    )
    p.add_argument("--reward_creativity_mode", choices=["amd", "structure_matcher"],
                   default="amd",
                   help="creativity/novelty reward source. amd=fast training proxy; "
                        "structure_matcher=eval-like strict unique∧novel using "
                        "pymatgen StructureMatcher buckets.")
    p.add_argument("--reward_validity_mode", choices=["smact", "eval"], default="smact",
                   help="comp_valid reward source. smact=composition validity only; "
                        "eval=SMACT composition validity AND structure_validity.")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_iters", type=int, default=2000)
    p.add_argument("--ckpt_every", type=int, default=200)
    p.add_argument(
        "--ckpt_iters",
        default="",
        help="comma-separated additional outer iterations to checkpoint",
    )
    p.add_argument(
        "--save_best_checkpoints",
        choices=["true", "false"],
        default="false",
        help="save pre-update raw-smeta best, EMA-smoothed best, and spaced "
             "top-K online candidates; disabled by default",
    )
    p.add_argument(
        "--best_checkpoint_ema_span",
        type=int,
        default=5,
        help="EMA span for online smeta checkpoint selection (default: EMA5)",
    )
    p.add_argument(
        "--best_checkpoint_top_k",
        type=int,
        default=3,
        help="number of EMA-ranked online candidates retained",
    )
    p.add_argument(
        "--best_checkpoint_min_iter_gap",
        type=int,
        default=5,
        help="minimum policy-iteration distance between retained top-K candidates",
    )
    p.add_argument(
        "--deterministic",
        choices=["true", "false"],
        default="false",
        help="enable deterministic PyTorch algorithms where supported; recorded "
             "for reproduction diagnostics and may be slower",
    )
    p.add_argument(
        "--repro_fingerprints",
        choices=["true", "false"],
        default="false",
        help="record rollout/reward/policy numeric fingerprints each iteration",
    )
    p.add_argument(
        "--save_training_state",
        choices=["true", "false"],
        default="false",
        help="atomically maintain checkpoints/training_state_latest.pt with "
             "policy/ref/optimizer/RNG for exact resume",
    )
    p.add_argument(
        "--training_state_every",
        type=int,
        default=0,
        help="atomically refresh full state every N completed iterations; 0 follows checkpoints",
    )
    p.add_argument(
        "--heartbeat_file",
        default=os.environ.get("FIELDFORGE_HEARTBEAT_FILE", ""),
        help="optional atomic JSON stage heartbeat for the external watchdog",
    )
    p.add_argument(
        "--resume",
        type=str,
        default="",
        help="full GRPO training_state_latest.pt to continue",
    )
    p.add_argument(
        "--resume_allow_provenance_mismatch",
        choices=["true", "false"],
        default="false",
        help="diagnostic escape hatch for source/environment mismatch; never "
             "enabled in a matched reproduction run",
    )
    # reward weights (paper: creativity/stability/comp_div/struct_div = 1/1/1/0.1)
    p.add_argument("--w_metastable", type=float, default=0.0,
                   help="crisp ehull<=0.1 crutch, off by default (unnecessary once "
                        "creativity is continuous).")
    p.add_argument("--w_soft_metastable", type=float, default=0.0,
                   help="dense metastable reward: 1 below tau, decays to 0 at "
                        "--reward_soft_meta_margin.")
    p.add_argument("--w_msun_product", type=float, default=0.0,
                   help="direct MSUN proxy: soft_metastable × novel_unique gate "
                        "(× comp_valid when --nu_gate_compv is set).")
    p.add_argument("--w_valid_soft_metastable", type=float, default=0.0,
                   help="bounded vNext shaping term: validity × soft metastability")
    p.add_argument("--w_valid_creativity", type=float, default=0.0,
                   help="bounded vNext shaping term: validity × creativity")
    p.add_argument("--w_stability", type=float, default=1.0)
    p.add_argument("--w_creativity", type=float, default=1.0)
    p.add_argument("--w_comp_diversity", type=float, default=1.0)
    p.add_argument(
        "--comp_diversity_mode",
        choices=[
            "element_fraction",
            "crystalite_embedding",
            "hybrid_poly",
            "hybrid_rbf",
            "set_rbf",
        ],
        default="element_fraction",
        help=(
            "composition diversity feature: legacy 95-D element fractions, "
            "or frozen Crystalite element embeddings with Chemeleon2-style MMD"
        ),
    )
    p.add_argument("--w_struct_diversity", type=float, default=0.1)
    p.add_argument("--w_comp_valid", type=float, default=0.5)
    p.add_argument("--smoke", action="store_true", help="tiny self-check run")
    return p.parse_args()


def reconcile_resume_diagnostics(out_dir: Path, start_iter: int) -> None:
    """Keep the committed diagnostics prefix and archive any uncommitted tail."""
    path = out_dir / "diagnostics.jsonl"
    if start_iter <= 0 or not path.is_file():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    committed: list[str] = []
    tail: list[str] = []
    committed_iters: list[int] = []
    for line in lines:
        try:
            iteration = int(json.loads(line)["iter"])
        except Exception:
            tail.append(line)
            continue
        if iteration < start_iter:
            committed.append(line)
            committed_iters.append(iteration)
        else:
            tail.append(line)
    if committed_iters != list(range(start_iter)):
        raise ValueError(
            "diagnostics do not contain the strict committed prefix required for resume"
        )
    if not tail:
        return
    history = out_dir / "resume_history"
    history.mkdir(parents=True, exist_ok=True)
    archived = history / f"diagnostics_tail_from_{start_iter:06d}_{time.time_ns()}.jsonl"
    archived.write_text("\n".join(tail) + "\n", encoding="utf-8")
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text("\n".join(committed) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    print(
        f"[grpo] archived {len(tail)} uncommitted diagnostics lines to {archived}",
        flush=True,
    )


def main():
    args = parse_args()
    if args.w_element_coverage < 0.0:
        raise ValueError("--w_element_coverage must be non-negative")
    if not 0.0 <= args.element_coverage_ema_decay < 1.0:
        raise ValueError("--element_coverage_ema_decay must be in [0,1)")
    if args.element_coverage_reward_scale <= 0.0:
        raise ValueError("--element_coverage_reward_scale must be positive")
    if min(
        args.element_coverage_js_coef,
        args.element_coverage_top1_coef,
        args.element_coverage_top4_coef,
    ) < 0.0:
        raise ValueError("element coverage objective coefficients must be non-negative")
    if args.w_element_coverage > 0.0:
        if args.reward_backend != "standard":
            raise ValueError("element coverage reward currently requires standard backend")
        if args.reward_standardize != "false":
            raise ValueError("element coverage experiments require raw v22 rewards")
        if not args.element_coverage_init_samples and not args.element_coverage_init_audit:
            raise ValueError("element coverage reward requires an EMA initializer")
        if args.element_coverage_init_samples:
            if not Path(args.element_coverage_init_samples).is_file():
                raise FileNotFoundError(args.element_coverage_init_samples)
        elif not Path(args.element_coverage_init_audit).is_file():
            raise FileNotFoundError(args.element_coverage_init_audit)
        if args.element_coverage_mode in {"atom", "both"} and not args.element_coverage_init_samples:
            raise ValueError("atom/both element coverage requires saved base samples")
        if args.element_coverage_target == "base" and not args.element_coverage_init_samples:
            raise ValueError("base element target requires saved base samples")
    if args.training_state_every < 0:
        raise ValueError("--training_state_every must be non-negative")
    heartbeat = RunHeartbeat(args.heartbeat_file)
    heartbeat.emit("process_start", output_dir=args.output_dir)
    structure_guard_config = StructureGuardConfig(
        min_interatomic_distance=args.reward_min_dist,
        min_volume=args.reward_guard_min_volume,
        min_volume_per_atom=args.reward_guard_min_volume_per_atom,
        min_lattice_singular_value=args.reward_guard_min_singular_value,
        max_lattice_condition_number=args.reward_guard_max_condition_number,
        min_normalized_gram_determinant=args.reward_guard_min_normalized_gram_det,
    )
    deterministic = args.deterministic == "true"
    if deterministic:
        # Must be set before the first CUDA GEMM to make cuBLAS deterministic.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    eta_by_channel = {
        "type": args.eta if args.eta_type is None else args.eta_type,
        "frac": args.eta if args.eta_frac is None else args.eta_frac,
        "lat": args.eta if args.eta_lat is None else args.eta_lat,
    }
    if any(value < 0.0 for value in eta_by_channel.values()):
        raise ValueError(f"channel eta values must be non-negative: {eta_by_channel}")
    if args.kl_coef < 0.0 or args.global_anchor_kl_coef < 0.0:
        raise ValueError("local/global anchor KL coefficients must be non-negative")
    local_kl_coef_by_channel = {
        "type": args.kl_coef if args.kl_coef_type < 0.0 else args.kl_coef_type,
        "frac": args.kl_coef if args.kl_coef_frac < 0.0 else args.kl_coef_frac,
        "lat": args.kl_coef if args.kl_coef_lat < 0.0 else args.kl_coef_lat,
    }
    if any(value < 0.0 for value in local_kl_coef_by_channel.values()):
        raise ValueError("channel-local KL coefficients must be non-negative")
    channel_specific_local_kl = any(
        value != args.kl_coef for value in local_kl_coef_by_channel.values()
    )
    local_kl_enabled = any(value > 0.0 for value in local_kl_coef_by_channel.values())
    if args.lemat_novelty_scale <= 0.0 or args.lemat_unique_scale <= 0.0:
        raise ValueError("LeMat AMD scales must be positive")
    if args.global_anchor_ckpt and not Path(args.global_anchor_ckpt).is_file():
        raise FileNotFoundError(
            f"global anchor checkpoint not found: {args.global_anchor_ckpt}"
        )
    if args.advantage_shrinkage_prior < 0.0:
        raise ValueError("advantage_shrinkage_prior must be non-negative")
    if not 0.0 <= args.geometry_lr_scale <= 1.0:
        raise ValueError("geometry_lr_scale must be in [0, 1]")
    if args.best_checkpoint_ema_span <= 0:
        raise ValueError("best_checkpoint_ema_span must be positive")
    if args.best_checkpoint_top_k <= 0:
        raise ValueError("best_checkpoint_top_k must be positive")
    if args.best_checkpoint_min_iter_gap < 0:
        raise ValueError("best_checkpoint_min_iter_gap must be non-negative")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed, deterministic=deterministic)

    resume_state = load_checkpoint(args.resume) if args.resume else None
    if resume_state is not None:
        if int(resume_state.get("training_state_version", 0)) != TRAINING_STATE_VERSION:
            raise ValueError(
                "--resume requires a full GRPO training state with "
                f"training_state_version={TRAINING_STATE_VERSION}"
            )
        validate_resume_args(resume_state["training_args"], vars(args))
    init_checkpoint = args.resume if resume_state is not None else args.base_ckpt

    print(
        f"[grpo] loading {'resume state' if resume_state is not None else 'base policy'} "
        f"{init_checkpoint} (base_sample_mode={args.base_sample_mode}, "
        f"seed={args.seed}, deterministic={deterministic})",
        flush=True,
    )
    ckpt = resume_state if resume_state is not None else load_checkpoint(args.base_ckpt)
    policy, ma, type_encoding = build_model_with_encoding_from_ckpt(
        ckpt=ckpt,
        device=device,
        sample_mode="regular" if resume_state is not None else args.base_sample_mode,
        require_ema=resume_state is None,
        eval_mode=False,
    )
    if args.reuse_policy_forward:
        if args.logp_mode != "per_step" or args.global_anchor_kl_coef > 0 or not local_kl_enabled:
            raise ValueError("--reuse_policy_forward requires per_step logp and only local KL")
        if any(float(ma.get(k, 0.0)) != 0 for k in ("dropout", "attn_dropout")):
            raise ValueError("--reuse_policy_forward requires zero dropout and attention dropout")
    if args.fused_adamw and device.type != "cuda":
        raise ValueError("--fused_adamw requires CUDA")
    print(
        f"[grpo] reuse_policy_forward={args.reuse_policy_forward} "
        f"compile_blocks={args.compile_blocks} fused_adamw={args.fused_adamw}",
        flush=True,
    )
    if args.compile_blocks:
        # Keep the same block implementation for behavior and policy log-probabilities.
        policy.trunk.compile_blocks(training_only=False)
    ref = copy.deepcopy(policy).eval()
    if resume_state is not None:
        ref.load_state_dict(resume_state["ref_state_dict"], strict=True)
    for q in ref.parameters():
        q.requires_grad_(False)
    global_ref = None
    if args.global_anchor_kl_coef > 0.0:
        if resume_state is not None:
            if "global_ref_state_dict" not in resume_state:
                raise ValueError(
                    "global-anchor resume requires global_ref_state_dict"
                )
            global_ref = copy.deepcopy(policy).eval()
            global_ref.load_state_dict(
                resume_state["global_ref_state_dict"], strict=True
            )
        elif args.global_anchor_ckpt:
            global_ref = load_global_anchor_model(
                args.global_anchor_ckpt,
                device=device,
                sample_mode=args.base_sample_mode,
                expected_encoding=type_encoding,
            )
        else:
            global_ref = copy.deepcopy(policy).eval()
        for q in global_ref.parameters():
            q.requires_grad_(False)

    type_dim = int(policy.type_dim)
    use_mirage = bool(ma.get("use_mirage_infusion", False))
    mirage_emb = policy.mirage_embedding.detach().cpu() if use_mirage else None
    whiten_mode = str(ma.get("rf_whiten", "none"))
    whiten_stats = ma.get("rf_whiten_stats", None)
    lattice_repr = str(ma.get("lattice_repr", "y1"))
    frac_path = str(ma.get("rf_frac_path", "lattice"))
    zero_cent = bool(ma.get("rf_zero_centroid_velocity", False))
    nmax = int(ma.get("nmax", 20))
    time_map = str(ma.get("rf_time_map", "identity"))

    print(f"[grpo] mirage={use_mirage} whiten={whiten_mode} nmax={nmax} type_dim={type_dim}", flush=True)
    print(
        "[grpo] channel eta "
        f"type={eta_by_channel['type']:.6g} "
        f"frac={eta_by_channel['frac']:.6g} "
        f"lat={eta_by_channel['lat']:.6g} "
        f"frac_logprob_mode={args.frac_logprob_mode} "
        f"behavior_kl_target={args.behavior_kl_target:.6g} "
        f"local_kl_coef={args.kl_coef:.6g} "
        f"local_kl_channels={local_kl_coef_by_channel} "
        f"global_kl_coef={args.global_anchor_kl_coef:.6g} "
        f"global_anchor_ckpt={args.global_anchor_ckpt or '<policy-init>'} "
        f"advantage_grouping={args.advantage_grouping} "
        f"geometry_lr_scale={args.geometry_lr_scale:.6g}",
        flush=True,
    )

    ensure_dataset_splits(args.data_root, args.dataset_name)
    split = "train" if (Path(args.data_root) / "raw" / "train.csv").exists() else "all"
    ds = MP20Tokens(root=args.data_root, augment_translate=False, split=split, nmax=nmax)
    policy_metadata = {"model_args": ma, **type_encoding_fields(type_encoding)}
    allowed_mask = compute_allowed_elements(ds)
    # Reference-set (novelty + diversity) subsampling: Alex-MP-20 has 540k entries, and
    # tokens_to_structure + AMD precomputation over the full set cannot run. Draw one random
    # subsample, decode it once, and share it in three places (train_reduced/AMD/comp).
    # Novelty is therefore measured against the "subsample" rather than the full set
    # (acceptable for a reward proxy, slightly optimistic).
    items = ds.items
    element_coverage_targets = {}
    if args.w_element_coverage > 0.0:
        coverage_modes = (
            ("atom", "presence")
            if args.element_coverage_mode == "both"
            else (args.element_coverage_mode,)
        )
        for coverage_mode in coverage_modes:
            token_builder = (
                token_presence_distribution
                if coverage_mode == "presence"
                else token_atom_distribution
            )
            sample_builder = (
                sample_presence_distribution
                if coverage_mode == "presence"
                else sample_atom_distribution
            )
            element_coverage_targets[coverage_mode] = (
                sample_builder(args.element_coverage_init_samples)
                if args.element_coverage_target == "base"
                else token_builder(items)
            )
    if args.ref_subsample and len(items) > args.ref_subsample:
        rng = random.Random(0)
        items = [items[i] for i in rng.sample(range(len(items)), args.ref_subsample)]
        print(f"[grpo] ref subsample {len(ds.items)} -> {len(items)}", flush=True)
    print(f"[grpo] decoding {len(items)} reference structures ...", flush=True)
    ref_structs = [tokens_to_structure(it) for it in items]
    train_reduced = build_reduced_set(ref_structs)
    print(f"[grpo] train reduced comps={len(train_reduced)}", flush=True)

    print(f"[grpo] init NequIP stability logger (relax_mode={args.reward_relax_mode}) ...", flush=True)
    slogger = make_stability_logger(args.nequip_compile_path, args.thermo_ppd,
                                    relax_mode=args.reward_relax_mode)

    weights = {"creativity": args.w_creativity, "stability": args.w_stability,
               "comp_diversity": args.w_comp_diversity,
               "struct_diversity": args.w_struct_diversity,
               "comp_valid": args.w_comp_valid, "metastable": args.w_metastable,
               "soft_metastable": args.w_soft_metastable,
               "msun_product": args.w_msun_product,
               "valid_soft_metastable": args.w_valid_soft_metastable,
               "valid_creativity": args.w_valid_creativity,
               "stable": args.w_stable,
               "near_hull_topk": args.w_near_hull_topk,
               "stable_boundary": args.w_stable_boundary,
               "stable_cvar": args.w_stable_cvar,
               "element_coverage": args.w_element_coverage}
    lemat_weights = {
        "lemat_aligned_product": args.w_lemat_aligned_product,
        "lemat_soft_meta": args.w_lemat_soft_meta,
        "lemat_continuous_unique": args.w_lemat_unique,
        "lemat_novelty": args.w_lemat_novelty,
        "comp_valid": args.w_comp_valid,
    }
    adamw_options = {"fused": True} if args.fused_adamw else {}
    optimizer_partition = None
    if args.geometry_lr_scale == 1.0:
        # Keep the original parameter ordering and single-group optimizer
        # exactly intact whenever M3 is disabled.
        opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, **adamw_options)
    else:
        param_groups, optimizer_partition = build_channel_protected_param_groups(
            policy,
            base_lr=args.lr,
            geometry_lr_scale=args.geometry_lr_scale,
        )
        opt = torch.optim.AdamW(param_groups, **adamw_options)
    if resume_state is not None:
        opt.load_state_dict(resume_state["optimizer_state_dict"])
    lr_scheduler = OuterLRScheduler(
        opt,
        mode=args.outer_lr_schedule,
        base_lr=args.lr,
        max_iters=args.max_iters,
        stage_boundaries=args.lr_stage_boundaries,
        stage_values=args.lr_stage_values,
        peak_lr=args.lr_peak,
        peak_iter=args.lr_peak_iter,
        end_lr=args.lr_end,
        adaptive_min_lr=args.lr_adaptive_min,
        adaptive_max_lr=args.lr_adaptive_max,
        adaptive_late_cap=args.lr_adaptive_late_cap,
        adaptive_late_iter=args.lr_adaptive_late_iter,
        adaptive_cooldown=args.lr_adaptive_cooldown,
    )
    if resume_state is not None:
        saved_scheduler = resume_state.get("outer_lr_scheduler_state")
        if saved_scheduler is None and args.outer_lr_schedule != "constant":
            raise ValueError("scheduled-LR resume requires outer_lr_scheduler_state")
        if saved_scheduler is not None:
            lr_scheduler.load_state_dict(saved_scheduler)
    start_iter = int(resume_state.get("iter", 0)) if resume_state is not None else 0
    if start_iter > args.max_iters:
        raise ValueError(
            f"resume iter {start_iter} exceeds requested max_iters {args.max_iters}"
        )

    out_dir = Path(args.output_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    if resume_state is not None:
        reconcile_resume_diagnostics(out_dir, start_iter)
    save_best_checkpoints = args.save_best_checkpoints == "true"
    repo_root = Path(__file__).resolve().parents[3]
    provenance = collect_execution_provenance(
        repo_root=repo_root,
        base_checkpoint=args.base_ckpt,
        source_files=provenance_source_files(),
        device=device,
    )
    if resume_state is not None:
        saved_identity = provenance_identity(resume_state["provenance"])
        current_identity = provenance_identity(provenance)
        if (saved_identity != current_identity
                and args.resume_allow_provenance_mismatch != "true"):
            raise ValueError(
                "resume provenance differs from the saved training state; "
                "use a matching source/environment/base or explicitly set "
                "--resume_allow_provenance_mismatch true for a non-matched "
                "diagnostic continuation"
            )
    online_checkpoint_manager = None
    if save_best_checkpoints:
        restored_online_state = None
        if resume_state is not None:
            restored_online_state = resume_state.get("online_checkpoint_state")
            if restored_online_state is None:
                raise ValueError(
                    "best-checkpoint resume requires online_checkpoint_state; "
                    "the original run must have --save_best_checkpoints true"
                )
        online_checkpoint_manager = OnlineCheckpointManager(
            output_dir=out_dir,
            ema_span=args.best_checkpoint_ema_span,
            top_k=args.best_checkpoint_top_k,
            min_iter_gap=args.best_checkpoint_min_iter_gap,
            restored_state=restored_online_state,
        )
    run_manifest = {
        "entrypoint": "fieldforge.rl.train_rf_grpo",
        "transition_density_revision": "td1_minimum_image_v1",
        "args": vars(args),
        "reproducibility": provenance,
        "resolved": {
            "eta_by_channel": eta_by_channel,
            "whiten_mode": whiten_mode,
            "frac_path": frac_path,
            "time_map": time_map,
            "zero_centroid_velocity": zero_cent,
            "nmax": nmax,
            "type_dim": type_dim,
            "start_iter": start_iter,
            "optimizer_partition": optimizer_partition,
            "outer_lr_schedule": args.outer_lr_schedule,
            "reward_backend": args.reward_backend,
            "reward_weights": (
                lemat_weights if args.reward_backend == "lemat" else weights
            ),
            "element_coverage": {
                "enabled": args.w_element_coverage > 0.0,
                "target": f"full training split {args.element_coverage_mode} distribution",
                "mode": args.element_coverage_mode,
                "target_mode": args.element_coverage_target,
                "adaptive": args.element_coverage_adaptive == "true",
                "initial_audit": args.element_coverage_init_audit or None,
                "initial_samples": args.element_coverage_init_samples or None,
                "initial_label": args.element_coverage_init_label,
                "ema_decay": args.element_coverage_ema_decay,
                "reward_scale": args.element_coverage_reward_scale,
                "js_coef": args.element_coverage_js_coef,
                "top1_coef": args.element_coverage_top1_coef,
                "top4_coef": args.element_coverage_top4_coef,
                "quality_gate": args.element_coverage_quality_gate,
            },
            "local_kl_coef_by_channel": local_kl_coef_by_channel,
            "global_anchor": {
                "checkpoint": args.global_anchor_ckpt or None,
                "sha256": (
                    sha256_file(args.global_anchor_ckpt)
                    if args.global_anchor_ckpt
                    else None
                ),
            },
            "best_checkpointing": {
                "enabled": save_best_checkpoints,
                "timing": "pre_update",
                "score": "mean(reward.soft_metastable)",
                "ema_span": args.best_checkpoint_ema_span,
                "top_k": args.best_checkpoint_top_k,
                "min_iter_gap": args.best_checkpoint_min_iter_gap,
            },
        },
    }
    manifest_path = (
        out_dir / "run_config.json"
        if start_iter == 0
        else out_dir / f"run_config_resume_iter_{start_iter:06d}.json"
    )
    manifest_path.write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # diversity/creativity reference set (one-off precomputation): AMDs grouped by reduced
    # formula + composition vectors. Reuses the ref_structs decoded above (subsample included).
    from fieldforge.rl.grpo.grpo_amd import build_reference_amd
    from fieldforge.rl.grpo.grpo_diversity import (
        composition_embedding_vector,
        composition_presence_vector,
        composition_vector,
    )
    print(f"[grpo] precompute reference AMD (k={args.amd_k}) + comp vecs ...", flush=True)
    reference_amd = build_reference_amd(ref_structs, k=args.amd_k)
    standardized_amd = (
        standardize_reference_amd(reference_amd)
        if reference_amd and args.reward_backend == "standard" else None
    )
    comp_element_embeddings = None
    reference_comp_embedding = None
    embedding_modes = {"crystalite_embedding", "hybrid_poly", "hybrid_rbf"}
    if args.comp_diversity_mode in embedding_modes:
        if not hasattr(type_encoding, "z_to_enc"):
            raise ValueError(
                "crystalite_embedding composition diversity requires a "
                "lookup-table type encoding"
            )
        with torch.no_grad():
            element_codes = type_encoding.z_to_enc.to(device=device)
            comp_element_embeddings = (
                policy.type_proj(element_codes).detach().cpu().numpy()
            )
        reference_comp_embedding = np.stack([
            composition_embedding_vector(s, comp_element_embeddings)
            for s in ref_structs if s is not None
        ])
        if args.comp_diversity_mode == "crystalite_embedding":
            reference_comp = reference_comp_embedding
        else:
            reference_comp = np.stack([
                composition_vector(s) for s in ref_structs if s is not None
            ])
    elif args.comp_diversity_mode == "set_rbf":
        reference_comp = np.stack([
            composition_presence_vector(s) for s in ref_structs if s is not None
        ])
    else:
        reference_comp = np.stack([
            composition_vector(s) for s in ref_structs if s is not None
        ])
    print(
        f"[grpo] ref AMD groups={len(reference_amd)} "
        f"comp_mode={args.comp_diversity_mode} comp_vecs={reference_comp.shape} "
        f"embedding_vecs={None if reference_comp_embedding is None else reference_comp_embedding.shape}",
        flush=True,
    )
    reference_matcher_index = None
    if args.reward_creativity_mode == "structure_matcher":
        print("[grpo] precompute StructureMatcher reference buckets ...", flush=True)
        reference_matcher_index = build_structure_matcher_index(ref_structs)
        n_ref_matcher = sum(
            len(v) for v in reference_matcher_index["buckets"].values()
        ) + len(reference_matcher_index["fallback"])
        print(
            "[grpo] StructureMatcher buckets="
            f"{len(reference_matcher_index['buckets'])} refs={n_ref_matcher} "
            f"fallback={len(reference_matcher_index['fallback'])}",
            flush=True,
        )

    element_coverage_trackers = {}
    if args.w_element_coverage > 0.0:
        coverage_modes = (
            ("atom", "presence")
            if args.element_coverage_mode == "both"
            else (args.element_coverage_mode,)
        )
        for coverage_mode in coverage_modes:
            sample_builder = (
                sample_presence_distribution
                if coverage_mode == "presence"
                else sample_atom_distribution
            )
            if args.element_coverage_init_samples:
                element_coverage_initial = sample_builder(
                    args.element_coverage_init_samples
                )
            else:
                element_coverage_initial = audit_presence_distribution(
                    args.element_coverage_init_audit,
                    args.element_coverage_init_label,
                )
            element_coverage_trackers[coverage_mode] = ElementCoverageEMA(
                element_coverage_targets[coverage_mode],
                element_coverage_initial,
                decay=args.element_coverage_ema_decay,
                reward_scale=args.element_coverage_reward_scale,
                mode=coverage_mode,
                js_coef=args.element_coverage_js_coef,
                top1_coef=args.element_coverage_top1_coef,
                top4_coef=args.element_coverage_top4_coef,
            )
        if resume_state is not None:
            saved_element_states = resume_state.get("element_coverage_states")
            if saved_element_states is None and len(element_coverage_trackers) == 1:
                legacy_state = resume_state.get("element_coverage_state")
                saved_element_states = (
                    {next(iter(element_coverage_trackers)): legacy_state}
                    if legacy_state is not None else None
                )
            if saved_element_states is None:
                raise ValueError("element coverage resume requires saved EMA state")
            for coverage_mode, tracker in element_coverage_trackers.items():
                if coverage_mode not in saved_element_states:
                    raise ValueError(f"missing {coverage_mode} element coverage state")
                tracker.load_state_dict(saved_element_states[coverage_mode])
        print(
            "[grpo] element coverage enabled "
            f"weight={args.w_element_coverage:.6g} "
            f"mode={args.element_coverage_mode} "
            f"target={args.element_coverage_target} "
            f"adaptive={args.element_coverage_adaptive} "
            f"gate={args.element_coverage_quality_gate} "
            f"decay={args.element_coverage_ema_decay:.6g} "
            f"init={args.element_coverage_init_samples or args.element_coverage_init_label}",
            flush=True,
        )

    B = args.batch_size
    max_iters = 2 if args.smoke else args.max_iters
    extra_checkpoint_iters = {
        int(value.strip()) for value in args.ckpt_iters.split(",") if value.strip()
    }
    if any(value <= 0 or value > max_iters for value in extra_checkpoint_iters):
        raise ValueError("ckpt_iters values must be in [1, max_iters]")
    if resume_state is not None:
        # Restore only after model/dataset/reference preprocessing; otherwise
        # initialization work can consume RNG and shift the resumed rollout.
        restore_rng_state(resume_state["rng_state"])
        print(f"[grpo] resumed full training state at iter {start_iter}", flush=True)
    record_fingerprints = args.repro_fingerprints == "true"
    for it in range(start_iter, max_iters):
        t0 = time.time()
        heartbeat.emit("iteration_start", iteration=it + 1)
        outer_lr = lr_scheduler.begin_iter(it)
        repro_diagnostics: dict[str, object] = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        # MiAd: full-nmax pad_mask (mirage dropped at decode). Non-mirage TODO: empirical N.
        pad_mask = torch.zeros(B, nmax, dtype=torch.bool, device=device)

        policy.eval()
        heartbeat.emit("rollout_start", iteration=it + 1, batch_size=B)
        traj = sde_rollout(
            policy, pad_mask, type_dim, num_steps=args.num_steps,
            eta_type=eta_by_channel["type"],
            eta_frac=eta_by_channel["frac"],
            eta_lat=eta_by_channel["lat"],
            whiten_mode=whiten_mode, whiten_stats=whiten_stats,
            frac_path=frac_path, zero_centroid_velocity=zero_cent, time_map=time_map,
            frac_logprob_mode=args.frac_logprob_mode,
        )
        heartbeat.emit("rollout_done", iteration=it + 1)
        if record_fingerprints:
            repro_diagnostics["rollout_final"] = tensor_fingerprint(traj.final)
        structs = decode_to_structures(
            traj.final, type_encoding=type_encoding, mirage_emb=mirage_emb,
            allowed_mask=allowed_mask, lattice_repr=lattice_repr,
            use_mirage=use_mirage, base_pad_mask=pad_mask,
        )
        heartbeat.emit("decode_done", iteration=it + 1, structures=len(structs))
        heartbeat.emit(
            "reward_relax_start",
            iteration=it + 1,
            relax_steps=args.reward_relax_steps,
        )
        reward_structures = structs
        shallow_guard_summary: dict[str, object] = {}
        if args.reward_relax_mode == "batch":
            if args.reward_backend == "lemat":
                ehull, reward_structures = reward_ehull_batch(
                    slogger,
                    structs,
                    args.reward_relax_steps,
                    min_dist=args.reward_min_dist,
                    return_structures=True,
                    guard_config=structure_guard_config,
                    guard_diagnostics=shallow_guard_summary,
                    heartbeat=heartbeat,
                    heartbeat_stage="shallow_relax",
                )
            else:
                ehull = reward_ehull_batch(
                    slogger,
                    structs,
                    args.reward_relax_steps,
                    min_dist=args.reward_min_dist,
                    guard_config=structure_guard_config,
                    guard_diagnostics=shallow_guard_summary,
                    heartbeat=heartbeat,
                    heartbeat_stage="shallow_relax",
                )
        else:
            guard_results = [
                check_structure_for_relaxation(s, structure_guard_config)
                for s in structs
            ]
            shallow_guard_summary.update(summarize_guard_results(guard_results))
            heartbeat.emit(
                "shallow_relax_guard",
                iteration=it + 1,
                **shallow_guard_summary,
            )
            if args.reward_backend == "lemat":
                sequential_results = []
                for sample_index, (struct, guard_result) in enumerate(
                    zip(structs, guard_results)
                ):
                    heartbeat.emit(
                        "shallow_relax_serial_progress",
                        iteration=it + 1,
                        sample_index=sample_index,
                        total=len(structs),
                        accepted=guard_result.accepted,
                    )
                    sequential_results.append(
                        reward_ehull_with_structure(
                            slogger,
                            struct,
                            args.reward_relax_steps,
                            structure_guard_config,
                        )
                        if guard_result.accepted else (np.nan, None)
                    )
                ehull = np.asarray(
                    [result[0] for result in sequential_results], dtype=np.float32
                )
                reward_structures = [
                    result[1] for result in sequential_results
                ]
            else:
                ehull_values = []
                for sample_index, (struct, guard_result) in enumerate(
                    zip(structs, guard_results)
                ):
                    heartbeat.emit(
                        "shallow_relax_serial_progress",
                        iteration=it + 1,
                        sample_index=sample_index,
                        total=len(structs),
                        accepted=guard_result.accepted,
                    )
                    ehull_values.append(
                        reward_ehull(
                            slogger,
                            struct,
                            args.reward_relax_steps,
                            structure_guard_config,
                        )
                        if guard_result.accepted else np.nan
                    )
                ehull = np.asarray(ehull_values, dtype=np.float32)
            heartbeat.emit(
                "shallow_relax_done",
                iteration=it + 1,
                finite=int(np.isfinite(ehull).sum()),
            )
        # anti-hack: physical floor gate; garbage negative ehull (e.g. -38) coaxed out by
        # degenerate geometry is treated as a failure
        ehull = sanitize_ehull(ehull, floor=args.reward_ehull_floor)
        # two-stage relaxation: near-hull candidates (ehull<=cutoff) are relaxed again, deeply,
        # aligning the reward depth with eval + closing the hack
        n_deep = 0
        if args.reward_relax_deep_steps > 0:
            cand = np.isfinite(ehull) & (ehull <= args.reward_relax_deep_cutoff)
            n_deep = int(cand.sum())
            if args.reward_backend == "lemat":
                if args.reward_relax_mode == "batch":
                    deep_fn = lambda subset, steps: reward_ehull_batch(  # noqa: E731
                        slogger,
                        subset,
                        steps,
                        min_dist=args.reward_min_dist,
                        return_structures=True,
                        guard_config=structure_guard_config,
                        heartbeat=heartbeat,
                        heartbeat_stage="deep_relax",
                    )
                else:
                    def deep_fn(subset, steps):
                        results = [
                            reward_ehull_with_structure(
                                slogger, s, steps, structure_guard_config
                            )
                            for s in subset
                        ]
                        return (
                            np.asarray(
                                [result[0] for result in results], dtype=np.float32
                            ),
                            [result[1] for result in results],
                        )

                ehull, reward_structures = apply_deep_relax_with_structures(
                    ehull,
                    reward_structures,
                    structs,
                    deep_steps=args.reward_relax_deep_steps,
                    cutoff=args.reward_relax_deep_cutoff,
                    relax_fn=deep_fn,
                )
            else:
                if args.reward_relax_mode == "batch":
                    deep_fn = lambda subset, steps: reward_ehull_batch(  # noqa: E731
                        slogger,
                        subset,
                        steps,
                        min_dist=args.reward_min_dist,
                        guard_config=structure_guard_config,
                        heartbeat=heartbeat,
                        heartbeat_stage="deep_relax",
                    )
                else:
                    deep_fn = lambda subset, steps: np.array(  # noqa: E731
                        [
                            reward_ehull(slogger, s, steps, structure_guard_config)
                            for s in subset
                        ],
                        dtype=np.float32,
                    )
                ehull = apply_deep_relax(
                    ehull, structs, deep_steps=args.reward_relax_deep_steps,
                    cutoff=args.reward_relax_deep_cutoff, relax_fn=deep_fn)
            ehull = sanitize_ehull(ehull, floor=args.reward_ehull_floor)
        if record_fingerprints:
            repro_diagnostics["ehull"] = numpy_fingerprint(ehull)
        tau = anneal_tau(it, start=args.reward_meta_tau_start,
                         end=args.reward_meta_tau_end,
                         anneal_iters=args.reward_meta_tau_anneal_iters)
        reward_base_kwargs = {
            "comp_diversity_mode": args.comp_diversity_mode,
            "comp_element_embeddings": comp_element_embeddings,
            "reference_comp_embedding": reference_comp_embedding,
            "stab_clip_hi": args.reward_stab_clip_hi,
            "stab_clip_lo": args.reward_stab_clip_lo,
            "nu_gate_bonus": args.nu_gate_bonus,
            "nu_gate_compv": args.nu_gate_compv,
            "nu_amd_uniqueness": args.nu_amd_uniqueness,
            "nu_amd_tol": args.nu_amd_tol,
            "near_hull_topk_frac": args.near_hull_topk_frac,
            "stable_boundary_margin": args.stable_boundary_margin,
            "stable_cvar_frac": args.stable_cvar_frac,
            "stable_cvar_margin": args.stable_cvar_margin,
            "creativity_mode": args.reward_creativity_mode,
            "validity_mode": args.reward_validity_mode,
            "reference_matcher_index": reference_matcher_index,
        }
        if args.reward_backend == "lemat":
            rew = compute_lemat_rewards(
                reward_structures,
                ehull=ehull,
                train_reduced=train_reduced,
                reference_amd=reference_amd,
                reference_comp=reference_comp,
                amd_k=args.amd_k,
                mode=args.lemat_reward_mode,
                it=it,
                meta_tau=tau,
                soft_meta_margin=args.reward_soft_meta_margin,
                novelty_scale=args.lemat_novelty_scale,
                novelty_scope=args.lemat_novelty_scope,
                unique_continuous_scale=args.lemat_unique_scale,
                unique_scope=args.lemat_unique_scope,
                weights=lemat_weights,
                base_kwargs=reward_base_kwargs,
                standardize=True,
            )
        else:
            rew = compute_rewards(
                structs, ehull=ehull, train_reduced=train_reduced,
                reference_amd=reference_amd, reference_comp=reference_comp,
                standardized_amd=standardized_amd,
                amd_k=args.amd_k, meta_tau=tau,
                soft_meta_margin=args.reward_soft_meta_margin,
                weights=weights, standardize=args.reward_standardize == "true",
                **reward_base_kwargs,
            )
        element_coverage_diag = None
        if element_coverage_trackers:
            mode_scores = []
            mode_diagnostics = {}
            for coverage_mode, tracker in element_coverage_trackers.items():
                element_scores, mode_diag = tracker.score_and_update(
                    structs,
                    finite_mask=np.isfinite(ehull),
                )
                if args.element_coverage_quality_gate == "mix":
                    quality_gate = 0.25 + 0.75 * rew["soft_metastable"]
                elif args.element_coverage_quality_gate == "metastable":
                    quality_gate = rew["soft_metastable"]
                else:
                    quality_gate = torch.ones_like(element_scores)
                adaptive_scale = (
                    adaptive_constraint_scale(float(mode_diag["ema_top4"]))
                    if args.element_coverage_adaptive == "true" else 1.0
                )
                element_scores = element_scores * quality_gate * adaptive_scale
                mode_diag["quality_gate"] = args.element_coverage_quality_gate
                mode_diag["adaptive_scale"] = adaptive_scale
                mode_diag["gated_reward_mean"] = float(element_scores.mean())
                mode_diag["gated_reward_std"] = float(element_scores.std(unbiased=False))
                mode_scores.append(element_scores)
                mode_diagnostics[coverage_mode] = mode_diag
            combined_element_scores = torch.stack(mode_scores).mean(dim=0)
            if len(mode_diagnostics) == 1:
                # Preserve the historical diagnostics schema for atom/presence.
                element_coverage_diag = next(iter(mode_diagnostics.values()))
            else:
                element_coverage_diag = {
                    "mode": args.element_coverage_mode,
                    "target_mode": args.element_coverage_target,
                    "adaptive": args.element_coverage_adaptive == "true",
                    "trackers": mode_diagnostics,
                    "gated_reward_mean": float(combined_element_scores.mean()),
                    "gated_reward_std": float(combined_element_scores.std(unbiased=False)),
                }
            rew["element_coverage"] = combined_element_scores
            rew["total"] = (
                rew["total"] + args.w_element_coverage * combined_element_scores
            )
        else:
            rew["element_coverage"] = torch.zeros_like(rew["total"])
        heartbeat.emit(
            "reward_done",
            iteration=it + 1,
            finite_ehull=int(np.isfinite(ehull).sum()),
        )
        online_checkpoint_event = None
        if online_checkpoint_manager is not None:
            online_valid_e = ehull[np.isfinite(ehull)]
            online_meta = (
                float((online_valid_e <= 0.1).mean())
                if online_valid_e.size else 0.0
            )
            online_stable = (
                float((online_valid_e <= 0.0).mean())
                if online_valid_e.size else 0.0
            )
            online_novelty, online_uniqueness = novel_unique_components(
                reward_structures,
                train_reduced,
                use_amd=args.nu_amd_uniqueness,
                amd_k=args.amd_k,
                amd_tol=args.nu_amd_tol,
            )
            online_checkpoint_event = (
                online_checkpoint_manager.observe_pre_update_policy(
                    policy=policy,
                    policy_iter=it,
                    raw_smeta=float(rew["soft_metastable"].mean().item()),
                    metrics={
                        "meta_rate": online_meta,
                        "stable_rate": online_stable,
                        "novelty_proxy_rate": float(online_novelty.mean().item()),
                        "uniqueness_proxy_rate": float(online_uniqueness.mean().item()),
                        "novel_unique_proxy_rate": float(
                            (online_novelty * online_uniqueness).mean().item()
                        ),
                        "comp_valid_rate": float(rew["comp_valid"].mean().item()),
                        "valid_ehull": int(online_valid_e.size),
                        "reward_mean": float(rew["total"].mean().item()),
                        "msun_product_mean": float(
                            rew["msun_product"].mean().item()
                        ),
                    },
                    checkpoint_context={
                        **policy_metadata,
                        "training_args": vars(args),
                        "provenance": provenance,
                    },
                )
            )
        # Grouped advantage by decoded atom count N (the core of the paper's GRPO: only equal-N
        # samples are comparable, which suppresses gradient variance). None structures go to
        # the N=0 group.
        natoms = torch.tensor(
            [len(s) if s is not None else 0 for s in structs],
            dtype=torch.long, device=device)
        advantage_diagnostics: dict[str, object] = {
            "mode": args.advantage_grouping,
        }
        if args.advantage_grouping == "natoms_shrinkage":
            adv, shrinkage_stats = shrinkage_group_advantages(
                rew["total"].to(device),
                natoms,
                prior_strength=args.advantage_shrinkage_prior,
                return_stats=True,
            )
            advantage_diagnostics["shrinkage"] = shrinkage_stats
        else:
            # batch uses one global group; natoms retains the legacy exact
            # within-N normalization for an explicit three-way comparison.
            group_ids = natoms if args.advantage_grouping == "natoms" else None
            adv = group_advantages(rew["total"].to(device), group_ids=group_ids)
        if record_fingerprints:
            repro_diagnostics["reward_advantage"] = tensor_fingerprint(
                {"reward_total": rew["total"], "advantage": adv}
            )

        # PPO clipped surrogate (ratio = cached behavior logp as the denominator; with
        # inner_epochs>1 the policy has already been updated → ratio≠1 and the clip takes
        # effect) + numerically stable analytic transition KL (k3 explodes at trajectory level).
        last = {"loss": torch.zeros(()), "pg_loss": torch.zeros(()),
                "kl": torch.zeros(()), "global_kl": torch.zeros(()),
                "gnorm": torch.zeros(()),
                "clipfrac": torch.zeros(()), "ratio_mean": torch.ones(()),
                "behavior_kl": torch.zeros(())}
        # dead batch (all rewards equal → no advantage signal): skip the update.
        skip = float(adv.std().item()) < 1e-6
        kl_skips = 0
        epoch_diags: list[dict] = []
        policy.train()
        heartbeat.emit(
            "optimizer_start",
            iteration=it + 1,
            inner_epochs=0 if skip else args.inner_epochs,
        )
        for inner_idx in range(0 if skip else args.inner_epochs):
            # random K-step subset → backprop memory ~ grad_steps/num_steps
            T = traj.num_steps()
            step_subset = select_grad_step_subset(
                T, args.grad_steps,
                strategy=args.grad_step_strategy,
                late_frac=args.grad_step_late_frac,
                rotation=it,
            )
            channel_metrics = {}
            policy_means = {} if args.reuse_policy_forward else None
            if args.logp_mode == "per_step":
                # DDPO/FlowGRPO per-step importance ratio (default): no ÷count so not strangled;
                # the single-step Δ is bounded so no explosion.
                lp_new_steps, lp_new_channels, score_rms = (
                    recompute_per_step_logp_with_channels(
                    policy, traj, step_subset, whiten_mode=whiten_mode,
                    whiten_stats=whiten_stats, time_map=time_map,
                    zero_centroid_velocity=zero_cent, policy_means=policy_means)
                )
                lp_old_steps = subset_per_step_logp_old(traj, step_subset)
                lp_old_steps = [lp.to(device) for lp in lp_old_steps]
                out = grpo_loss_per_step(lp_new_steps, lp_old_steps, adv,
                                         clip_eps=args.clip_eps)
                lp_old_channels = subset_per_step_channel_logp_old(traj, step_subset)
                for channel in ("type", "frac", "lat"):
                    old_c = [lp.to(device) for lp in lp_old_channels[channel]]
                    # Channel-only surrogate is diagnostic, not part of the
                    # optimized joint loss. Detach it so diagnostics cannot
                    # retain three additional autograd branches at full batch.
                    with torch.no_grad():
                        channel_out = grpo_loss_per_step(
                            [lp.detach() for lp in lp_new_channels[channel]],
                            old_c, adv, clip_eps=args.clip_eps,
                        )
                    if lp_new_channels[channel]:
                        delta_c = torch.stack([
                            new.detach() - old.detach()
                            for new, old in zip(lp_new_channels[channel], old_c)
                        ])
                        delta_mean = delta_c.mean()
                        delta_abs_mean = delta_c.abs().mean()
                    else:
                        delta_mean = 0.0
                        delta_abs_mean = 0.0
                    channel_metrics[channel] = {
                        "logratio_mean": delta_mean,
                        "logratio_abs_mean": delta_abs_mean,
                        "ratio_mean": channel_out["ratio_mean"],
                        "clipfrac": channel_out["clipfrac"],
                        "behavior_kl": channel_out["behavior_kl"],
                        "pg_loss": channel_out["pg_loss"],
                        "score_grad_rms": score_rms[channel],
                        "anchor_kl": 0.0,
                        "global_anchor_kl": 0.0,
                    }
            else:
                # trajectory-level single-scalar ratio (old, comparison only): normalize=true
                # strangles / false explodes.
                norm_logp = args.normalize_logp == "true"
                logp_new = recompute_trajectory_logprob(
                    policy, traj, whiten_mode=whiten_mode, whiten_stats=whiten_stats,
                    time_map=time_map, zero_centroid_velocity=zero_cent,
                    step_subset=step_subset, normalize=norm_logp)
                logp_old = subset_logp_from_cache(traj, step_subset, normalize=norm_logp).to(device)
                out = grpo_loss(logp_new, logp_old, adv, clip_eps=args.clip_eps, kl_coef=0.0)
                out["behavior_kl"] = torch.zeros((), device=device)
                out["logratio_mean"] = (logp_new.detach() - logp_old).mean()
                out["logratio_abs_mean"] = (logp_new.detach() - logp_old).abs().mean()
            pg_loss = out["loss"]
            kl = torch.zeros((), device=device)
            global_kl = torch.zeros((), device=device)
            kl_by_channel = {
                c: torch.zeros((), device=device) for c in ("type", "frac", "lat")
            }
            global_kl_by_channel = {
                c: torch.zeros((), device=device) for c in ("type", "frac", "lat")
            }
            if args.global_anchor_kl_coef > 0:
                if global_ref is None:
                    raise RuntimeError("global anchor coefficient set without global_ref")
                multi_kl_batch, multi_kl_channels = multi_anchor_transition_kl(
                    policy,
                    {"local": ref, "global": global_ref},
                    traj,
                    whiten_mode=whiten_mode,
                    whiten_stats=whiten_stats,
                    time_map=time_map,
                    zero_centroid_velocity=zero_cent,
                    step_subset=step_subset,
                )
                kl = multi_kl_batch["local"].mean()
                global_kl = multi_kl_batch["global"].mean()
                kl_by_channel = {
                    c: multi_kl_channels["local"][c].mean()
                    for c in ("type", "frac", "lat")
                }
                global_kl_by_channel = {
                    c: multi_kl_channels["global"][c].mean()
                    for c in ("type", "frac", "lat")
                }
            elif local_kl_enabled:
                kl_batch, kl_channel_batch = transition_kl(
                    policy, ref, traj, whiten_mode=whiten_mode, whiten_stats=whiten_stats,
                    time_map=time_map, zero_centroid_velocity=zero_cent,
                    step_subset=step_subset, return_by_channel=True,
                    policy_means=policy_means)
                kl = kl_batch.mean()
                kl_by_channel = {
                    c: kl_channel_batch[c].mean() for c in ("type", "frac", "lat")
                }
            del policy_means
            for channel in channel_metrics:
                channel_metrics[channel]["anchor_kl"] = kl_by_channel[channel]
                channel_metrics[channel]["global_anchor_kl"] = global_kl_by_channel[channel]

            diag = _optimizer_metrics({
                "epoch": inner_idx + 1,
                "step_subset": step_subset,
                "pg_loss": pg_loss,
                "anchor_kl": kl,
                "global_anchor_kl": global_kl,
                "behavior_kl": out["behavior_kl"],
                "ratio_mean": out["ratio_mean"],
                "logratio_mean": out["logratio_mean"],
                "logratio_abs_mean": out["logratio_abs_mean"],
                "clipfrac": out["clipfrac"],
                "gnorm": 0.0,
                "update_applied": False,
                "stop_reason": None,
                "channels": channel_metrics,
            })

            if (inner_idx > 0 and args.behavior_kl_target > 0
                    and diag["behavior_kl"] > args.behavior_kl_target):
                diag["stop_reason"] = "behavior_kl_target"
                epoch_diags.append(diag)
                last = {"loss": torch.zeros(()), "pg_loss": pg_loss.detach(),
                        "kl": kl.detach(), "global_kl": global_kl.detach(),
                        "gnorm": torch.zeros(()),
                        "clipfrac": out["clipfrac"].detach(),
                        "ratio_mean": out["ratio_mean"].detach(),
                        "behavior_kl": out["behavior_kl"].detach()}
                # No backward() follows this branch, so autograd's saved tensors
                # would otherwise stay reachable through the recomputed log-prob
                # and KL locals until the next outer iteration.  At batch96 that
                # retains roughly one full RF graph and OOMs the next rollout.
                opt.zero_grad(set_to_none=True)
                del pg_loss, kl, global_kl, kl_by_channel
                del global_kl_by_channel, out
                if args.global_anchor_kl_coef > 0:
                    del multi_kl_batch, multi_kl_channels
                elif local_kl_enabled:
                    del kl_batch, kl_channel_batch
                if args.logp_mode == "per_step":
                    del lp_new_steps, lp_new_channels, score_rms, lp_old_steps
                    del lp_old_channels
                else:
                    del logp_new, logp_old
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                break
            # KL circuit breaker (trust region): skip the update when the rollout has already
            # drifted too far, preventing the compounding divergence that followed the
            # v23-style KL spike (normal ~0.3-1.4, spiked to 21 before the collapse).
            if args.kl_skip_threshold > 0 and diag["anchor_kl"] > args.kl_skip_threshold:
                kl_skips += 1
                diag["stop_reason"] = "anchor_kl_threshold"
                epoch_diags.append(diag)
                last = {"loss": torch.zeros(()), "pg_loss": pg_loss.detach(),
                        "kl": kl.detach(), "global_kl": global_kl.detach(),
                        "gnorm": torch.zeros(()),
                        "clipfrac": out["clipfrac"].detach(),
                        "ratio_mean": out["ratio_mean"].detach(),
                        "behavior_kl": out["behavior_kl"].detach()}
                # This skip path also has no backward pass; release its graph
                # before recomputing another inner/outer update.
                opt.zero_grad(set_to_none=True)
                del pg_loss, kl, global_kl, kl_by_channel
                del global_kl_by_channel, out
                if args.global_anchor_kl_coef > 0:
                    del multi_kl_batch, multi_kl_channels
                elif local_kl_enabled:
                    del kl_batch, kl_channel_batch
                if args.logp_mode == "per_step":
                    del lp_new_steps, lp_new_channels, score_rms, lp_old_steps
                    del lp_old_channels
                else:
                    del logp_new, logp_old
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            if channel_specific_local_kl:
                local_kl_penalty = sum(
                    local_kl_coef_by_channel[channel] * kl_by_channel[channel]
                    for channel in ("type", "frac", "lat")
                )
            else:
                # Preserve the historical scalar path bit-for-bit by default.
                local_kl_penalty = args.kl_coef * kl
            loss = (
                pg_loss
                + local_kl_penalty
                + args.global_anchor_kl_coef * global_kl
            )
            if not loss_supports_backward(loss):
                diag["stop_reason"] = "no_grad_loss"
                epoch_diags.append(diag)
                last = {
                    "loss": loss.detach(),
                    "pg_loss": pg_loss.detach(),
                    "kl": kl.detach(),
                    "global_kl": global_kl.detach(),
                    "gnorm": torch.zeros((), device=device),
                    "clipfrac": out["clipfrac"].detach(),
                    "ratio_mean": out["ratio_mean"].detach(),
                    "behavior_kl": out["behavior_kl"].detach(),
                }
                opt.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            protected_snapshot = None
            type_head_snapshot = None
            if optimizer_partition is not None:
                protected_snapshot = capture_parameter_snapshot(
                    policy,
                    optimizer_partition["geometry_protected"]["names"],
                )
                type_head_names = [
                    name for name, _ in policy.named_parameters()
                    if name.startswith("heads.type_head.")
                ]
                type_head_snapshot = capture_parameter_snapshot(
                    policy, type_head_names
                )
            opt.zero_grad()
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            opt.step()
            if protected_snapshot is not None and type_head_snapshot is not None:
                diag["parameter_deltas"] = {
                    "geometry_protected": parameter_delta_metrics(
                        policy, protected_snapshot
                    ),
                    "type_head_control": parameter_delta_metrics(
                        policy, type_head_snapshot
                    ),
                }
            diag["gnorm"] = float(gnorm.detach().item())
            diag["update_applied"] = True
            epoch_diags.append(diag)
            last = {"loss": loss.detach(), "pg_loss": pg_loss.detach(),
                    "kl": kl.detach(), "global_kl": global_kl.detach(),
                    "gnorm": gnorm.detach(),
                    "clipfrac": out["clipfrac"].detach(),
                    "ratio_mean": out["ratio_mean"].detach(),
                    "behavior_kl": out["behavior_kl"].detach()}
        heartbeat.emit(
            "optimizer_done",
            iteration=it + 1,
            completed_inner_epochs=len(epoch_diags),
        )

        valid_e = ehull[np.isfinite(ehull)]
        meta = float((valid_e <= 0.1).mean()) if valid_e.size else 0.0
        stab0 = float((valid_e <= 0.0).mean()) if valid_e.size else 0.0
        if valid_e.size:
            e_lo, e_md, e_hi = (float(np.min(valid_e)), float(np.median(valid_e)),
                                float(np.max(valid_e)))
        else:
            e_lo = e_md = e_hi = float("nan")
        adv_std = float(adv.std().item())
        frac_boundary_rate = (
            float(torch.stack(traj.frac_boundary_crossing).mean().item())
            if traj.frac_boundary_crossing else 0.0
        )
        if device.type == "cuda":
            peak_allocated_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            peak_reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        else:
            peak_allocated_gb = 0.0
            peak_reserved_gb = 0.0
        print(
            f"[it {it}] reward={rew['total'].mean():.3f} "
            f"stab={rew['stability'].mean():.3f} creat={rew['creativity'].mean():.3f} "
            f"cdiv={rew['comp_diversity'].mean():.3f} sdiv={rew['struct_diversity'].mean():.3f} "
            f"ecov={rew['element_coverage'].mean():.3f} "
            f"smeta={rew['soft_metastable'].mean():.3f} msunp={rew['msun_product'].mean():.3f} "
            f"compv={rew['comp_valid'].mean():.3f} "
            f"topk={rew['near_hull_topk'].mean():.3f} "
            f"bdry={rew['stable_boundary'].mean():.3f} cvar={rew['stable_cvar'].mean():.3f} "
            f"| meta~{meta:.3f} stab0~{stab0:.3f} "
            f"tau={tau:.3f} deep={n_deep} "
            f"ehull[min/med/max]={e_lo:.2f}/{e_md:.2f}/{e_hi:.2f} adv_std={adv_std:.2f} "
            f"ehull_ok={valid_e.size}/{B} | pg={last['pg_loss']:.3f} "
            f"kl={last['kl']:.3f} gkl={last['global_kl']:.3f} "
            f"klskip={kl_skips} gnorm={last['gnorm']:.2f} "
            f"clipf={last['clipfrac']:.2f} bkl={last['behavior_kl']:.3g} "
            f"ratio={last['ratio_mean']:.3g} fracx={frac_boundary_rate:.3f} "
            f"mem={peak_allocated_gb:.2f}/{peak_reserved_gb:.2f}GB "
            f"({time.time()-t0:.1f}s)", flush=True)

        if epoch_diags:
            epoch_summary = " ".join(
                f"e{d['epoch']}[clip={d['clipfrac']:.3f},bkl={d['behavior_kl']:.3g},"
                f"akl={d['anchor_kl']:.3g},gakl={d['global_anchor_kl']:.3g},"
                f"g={d['gnorm']:.3g},"
                f"update={int(d['update_applied'])},stop={d['stop_reason'] or '-'}]"
                for d in epoch_diags
            )
            final_channels = epoch_diags[-1]["channels"]
            channel_summary = " ".join(
                f"{c}[dabs={m['logratio_abs_mean']:.3g},clip={m['clipfrac']:.3f},"
                f"bkl={m['behavior_kl']:.3g},akl={m['anchor_kl']:.3g},"
                f"gakl={m['global_anchor_kl']:.3g},"
                f"scoreg={m['score_grad_rms']:.3g},pg={m['pg_loss']:.3g}]"
                for c, m in final_channels.items()
            )
            print(f"[diag {it}] {epoch_summary} {channel_summary}", flush=True)

        diagnostic_record = {
            "iter": it,
            "learning_rate": outer_lr,
            "eta": eta_by_channel,
            "frac_logprob_mode": args.frac_logprob_mode,
            "num_steps": args.num_steps,
            "grad_steps": args.grad_steps,
            "inner_epochs_requested": args.inner_epochs,
            "behavior_kl_target": args.behavior_kl_target,
            "local_anchor_kl_coef": args.kl_coef,
            "local_anchor_kl_coef_by_channel": local_kl_coef_by_channel,
            "global_anchor_kl_coef": args.global_anchor_kl_coef,
            "advantage_diagnostics": advantage_diagnostics,
            "geometry_lr_scale": args.geometry_lr_scale,
            "optimizer_partition": optimizer_partition,
            "frac_boundary_crossing_rate": frac_boundary_rate,
            "channel_active_dims_mean": {
                "type": float((~pad_mask).sum(1).float().mean().item() * type_dim),
                "frac": float((~pad_mask).sum(1).float().mean().item() * 3),
                "lat": 6.0,
            },
            "cuda_peak_allocated_gb": peak_allocated_gb,
            "cuda_peak_reserved_gb": peak_reserved_gb,
            "reward_mean": float(rew["total"].mean().item()),
            "meta_rate": meta,
            "stable_rate": stab0,
            "valid_ehull": int(valid_e.size),
            "structure_guard": {
                "config": structure_guard_config.to_dict(),
                "shallow": shallow_guard_summary,
            },
            "epoch_diagnostics": epoch_diags,
        }
        if element_coverage_diag is not None:
            diagnostic_record["element_coverage"] = element_coverage_diag
        diagnostic_record["lr_scheduler"] = lr_scheduler.observe(it + 1, epoch_diags)
        if online_checkpoint_event is not None:
            diagnostic_record["online_checkpoint"] = online_checkpoint_event
        if record_fingerprints:
            repro_diagnostics["policy_after_update"] = model_fingerprint(policy)
            diagnostic_record["repro_fingerprints"] = repro_diagnostics
        with (out_dir / "diagnostics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(diagnostic_record, sort_keys=True) + "\n")

        should_checkpoint = (
            not args.smoke
            and (
                (it + 1) % args.ckpt_every == 0
                or (it + 1) in extra_checkpoint_iters
            )
        )
        if should_checkpoint:
            atomic_torch_save(
                {**policy_metadata, "model_state_dict": policy.state_dict(), "iter": it + 1},
                out_dir / "checkpoints" / f"iter_{it+1:06d}.pt",
            )
        if (not args.smoke and args.ref_refresh_every > 0
                and (it + 1) % args.ref_refresh_every == 0):
            # The existing reference is frozen. Update its weights and buffers in place.
            ref.load_state_dict(policy.state_dict(), strict=True)
            print(f"[grpo] refreshed frozen KL ref at iter {it+1}", flush=True)

        should_save_training_state = (
            not args.smoke
            and args.save_training_state == "true"
            and (
                should_checkpoint
                or (
                    args.training_state_every > 0
                    and (it + 1) % args.training_state_every == 0
                )
            )
        )
        if should_save_training_state:
            training_state = {
                "training_state_version": TRAINING_STATE_VERSION,
                "model_state_dict": policy.state_dict(),
                "ref_state_dict": ref.state_dict(),
                "global_ref_state_dict": (
                    global_ref.state_dict() if global_ref is not None else None
                ),
                "optimizer_state_dict": opt.state_dict(),
                "outer_lr_scheduler_state": lr_scheduler.state_dict(),
                "rng_state": capture_rng_state(),
                **policy_metadata,
                "iter": it + 1,
                "training_args": vars(args),
                "provenance": provenance,
            }
            if element_coverage_trackers:
                training_state["element_coverage_states"] = {
                    mode: tracker.state_dict()
                    for mode, tracker in element_coverage_trackers.items()
                }
                if len(element_coverage_trackers) == 1:
                    training_state["element_coverage_state"] = next(
                        iter(element_coverage_trackers.values())
                    ).state_dict()
            if online_checkpoint_manager is not None:
                training_state["online_checkpoint_state"] = (
                    online_checkpoint_manager.state_dict()
                )
            atomic_torch_save(
                training_state,
                out_dir / "checkpoints" / "training_state_latest.pt",
            )
            if online_checkpoint_manager is not None:
                online_checkpoint_manager.mark_training_state_persisted()
            print(f"[grpo] saved full training state at iter {it+1}", flush=True)
        heartbeat.emit("iteration_complete", iteration=it + 1)

    if args.smoke:
        print("[grpo] SMOKE OK", flush=True)
    heartbeat.emit("process_complete", completed_iterations=max_iters)


if __name__ == "__main__":
    main()
