"""Independent stability modules for long-horizon FieldForge GRPO.

This file deliberately contains no training-entrypoint side effects.  Modules
are implemented and CPU-tested here before they are wired into
``train_rf_grpo.py`` so each feature can remain opt-in and independently
ablatable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from fieldforge.rl.grpo.grpo_sampler import CHANNELS, GRPOTrajectory, _drift_mean


DEFAULT_GEOMETRY_PROTECTED_PREFIXES = (
    "coord_embed.",
    "lattice_embed.",
    "heads.coord_head.",
    "heads.coord_query.",
    "heads.coord_key.",
    "heads.lattice_head.",
    "trunk.gem.",
    "trunk.gems.",
)


def shrinkage_group_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor | None,
    *,
    prior_strength: float = 8.0,
    eps: float = 1e-4,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Natoms-conditioned advantages with a global shrinkage prior.

    For a group of size ``n``, ``alpha=n/(n+prior_strength)`` mixes the group
    distribution with the whole-batch distribution.  Singleton/small natoms
    groups therefore do not collapse to an artificial zero advantage, while
    well-populated groups approach ordinary within-group normalization.
    """

    rewards = rewards.to(torch.float32)
    if rewards.ndim != 1:
        raise ValueError(f"rewards must be rank-1, got shape={tuple(rewards.shape)}")
    if prior_strength < 0:
        raise ValueError("prior_strength must be non-negative")
    if group_ids is None:
        adv = (rewards - rewards.mean()) / (
            rewards.std(unbiased=False) + eps
        )
        stats = {
            "prior_strength": float(prior_strength),
            "global_mean": float(rewards.mean().item()),
            "global_std": float(rewards.std(unbiased=False).item()),
            "groups": {},
        }
        return (adv, stats) if return_stats else adv
    if group_ids.shape != rewards.shape:
        raise ValueError("group_ids must have the same shape as rewards")

    global_mean = rewards.mean()
    global_var = rewards.var(unbiased=False)
    adv = torch.empty_like(rewards)
    group_stats: dict[str, dict[str, float | int]] = {}
    for group in torch.unique(group_ids, sorted=True):
        mask = group_ids == group
        values = rewards[mask]
        n = int(values.numel())
        alpha = n / (n + float(prior_strength)) if prior_strength > 0 else 1.0
        alpha_t = rewards.new_tensor(alpha)
        group_mean = values.mean()
        group_var = values.var(unbiased=False)
        mixed_mean = alpha_t * group_mean + (1.0 - alpha_t) * global_mean
        # Variance of the two-component mixture, including separation between
        # the component means.  This avoids an underestimated scale when a
        # small group is far from the global population.
        mixed_var = (
            alpha_t * (group_var + (group_mean - mixed_mean).square())
            + (1.0 - alpha_t)
            * (global_var + (global_mean - mixed_mean).square())
        )
        mixed_std = mixed_var.clamp_min(0.0).sqrt()
        adv[mask] = (values - mixed_mean) / (mixed_std + eps)
        group_stats[str(int(group.item()))] = {
            "count": n,
            "alpha": float(alpha),
            "group_mean": float(group_mean.item()),
            "group_std": float(group_var.sqrt().item()),
            "mixed_mean": float(mixed_mean.item()),
            "mixed_std": float(mixed_std.item()),
        }

    stats = {
        "prior_strength": float(prior_strength),
        "global_mean": float(global_mean.item()),
        "global_std": float(global_var.sqrt().item()),
        "groups": group_stats,
    }
    return (adv, stats) if return_stats else adv


def build_channel_protected_param_groups(
    model: torch.nn.Module,
    *,
    base_lr: float,
    geometry_lr_scale: float = 0.2,
    protected_prefixes: Sequence[str] = DEFAULT_GEOMETRY_PROTECTED_PREFIXES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Partition trainable parameters into base and geometry-protected groups."""

    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    if not 0.0 <= geometry_lr_scale <= 1.0:
        raise ValueError("geometry_lr_scale must be in [0, 1]")

    base_params: list[torch.nn.Parameter] = []
    protected_params: list[torch.nn.Parameter] = []
    base_names: list[str] = []
    protected_names: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(name.startswith(prefix) for prefix in protected_prefixes):
            protected_params.append(parameter)
            protected_names.append(name)
        else:
            base_params.append(parameter)
            base_names.append(name)

    if not base_params:
        raise ValueError("channel-protected optimizer has no base parameters")
    if not protected_params:
        raise ValueError("channel-protected optimizer matched no geometry parameters")

    groups = [
        {"params": base_params, "lr": float(base_lr), "group_name": "base"},
        {
            "params": protected_params,
            "lr": float(base_lr * geometry_lr_scale),
            "group_name": "geometry_protected",
        },
    ]
    metadata = {
        "geometry_lr_scale": float(geometry_lr_scale),
        "protected_prefixes": list(protected_prefixes),
        "base": {
            "names": base_names,
            "parameter_count": sum(p.numel() for p in base_params),
        },
        "geometry_protected": {
            "names": protected_names,
            "parameter_count": sum(p.numel() for p in protected_params),
        },
    }
    return groups, metadata


@torch.no_grad()
def capture_parameter_snapshot(
    model: torch.nn.Module,
    names: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Clone a selected, usually small parameter subset before an update."""

    wanted = set(names)
    snapshot = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name in wanted
    }
    missing = wanted - set(snapshot)
    if missing:
        raise ValueError(f"snapshot parameter names not found: {sorted(missing)}")
    return snapshot


@torch.no_grad()
def parameter_delta_metrics(
    model: torch.nn.Module,
    before: Mapping[str, torch.Tensor],
) -> dict[str, float | int]:
    """Measure exact L2/RMS/relative parameter change for a selected group."""

    current = dict(model.named_parameters())
    count = 0
    delta_square_sum = 0.0
    before_square_sum = 0.0
    for name, old in before.items():
        if name not in current:
            raise ValueError(f"parameter disappeared after update: {name}")
        new = current[name].detach()
        delta_square_sum += float((new - old).double().square().sum().item())
        before_square_sum += float(old.double().square().sum().item())
        count += old.numel()
    delta_l2 = delta_square_sum**0.5
    before_l2 = before_square_sum**0.5
    return {
        "parameter_count": int(count),
        "delta_l2": float(delta_l2),
        "delta_rms": float((delta_square_sum / max(count, 1)) ** 0.5),
        "relative_delta_l2": float(delta_l2 / max(before_l2, 1e-30)),
    }


def multi_anchor_transition_kl(
    policy: torch.nn.Module,
    anchors: Mapping[str, torch.nn.Module],
    traj: GRPOTrajectory,
    *,
    whiten_mode: str = "none",
    whiten_stats: dict | None = None,
    autocast_dtype: torch.dtype | None = None,
    time_map: str = "identity",
    zero_centroid_velocity: bool = False,
    fixed_atom_types_rf: torch.Tensor | None = None,
    normalize: bool = True,
    step_subset: list[int] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    """Compute local/global transition KL with one shared policy forward graph.

    Reusing ``mean_policy`` for all anchors avoids constructing a second full
    policy graph when an immutable global anchor is added beside the local
    refreshable reference.
    """

    if not anchors:
        raise ValueError("at least one anchor is required")
    pad_mask = traj.pad_mask
    if pad_mask is None:
        raise ValueError("trajectory is missing pad_mask")
    real_mask = ~pad_mask
    batch_size = pad_mask.shape[0]
    real_atoms = real_mask.sum(dim=1).to(torch.float32)
    device = pad_mask.device
    totals = {
        name: torch.zeros(batch_size, device=device, dtype=torch.float32)
        for name in anchors
    }
    counts = torch.zeros(batch_size, device=device, dtype=torch.float32)
    channel_totals = {
        name: {
            channel: torch.zeros(batch_size, device=device, dtype=torch.float32)
            for channel in CHANNELS
        }
        for name in anchors
    }
    channel_counts = {
        channel: torch.zeros(batch_size, device=device, dtype=torch.float32)
        for channel in CHANNELS
    }

    steps = range(traj.num_steps()) if step_subset is None else step_subset
    for index in steps:
        state = {channel: traj.states[channel][index] for channel in CHANNELS}
        t_batch = torch.full(
            (batch_size,), traj.ts[index], device=device, dtype=torch.float32
        )
        kwargs = dict(
            whiten_mode=whiten_mode,
            whiten_stats=whiten_stats,
            autocast_dtype=autocast_dtype,
            time_map=time_map,
            zero_centroid_velocity=zero_centroid_velocity,
            fixed_atom_types_rf=fixed_atom_types_rf,
        )
        mean_policy = _drift_mean(
            policy,
            state,
            t_batch,
            pad_mask,
            real_mask,
            traj.dts[index],
            **kwargs,
        )
        with torch.no_grad():
            anchor_means = {
                name: _drift_mean(
                    anchor,
                    state,
                    t_batch,
                    pad_mask,
                    real_mask,
                    traj.dts[index],
                    **kwargs,
                )
                for name, anchor in anchors.items()
            }
        for channel in CHANNELS:
            sigma = traj.sigmas[channel][index]
            if sigma <= 0.0:
                continue
            dim = mean_policy[channel].shape[-1]
            active = (
                torch.full_like(real_atoms, float(dim))
                if channel == "lat"
                else real_atoms * dim
            )
            counts = counts + active
            channel_counts[channel] = channel_counts[channel] + active
            for name in anchors:
                value = (
                    (mean_policy[channel] - anchor_means[name][channel]).square()
                ).sum(dim=-1) / (2.0 * sigma * sigma)
                if channel != "lat":
                    value = value * real_mask.to(value.dtype)
                while value.dim() > 1:
                    value = value.sum(dim=1)
                totals[name] = totals[name] + value
                channel_totals[name][channel] = (
                    channel_totals[name][channel] + value
                )

    if normalize:
        totals = {
            name: value / counts.clamp_min(1.0)
            for name, value in totals.items()
        }
        channel_totals = {
            name: {
                channel: value / channel_counts[channel].clamp_min(1.0)
                for channel, value in per_channel.items()
            }
            for name, per_channel in channel_totals.items()
        }
    return totals, channel_totals
