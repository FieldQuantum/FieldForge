"""Stability evaluation: CHGNet relaxation metrics and thermodynamic stability metrics."""

# Copyright (c) Meta Platforms, Inc. and affiliates. (original chgnet_ portions)

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tqdm import tqdm

if TYPE_CHECKING:
    from fieldforge.core.calculate.hull import StabilityLogger


# ---------------------------------------------------------------------------
# Phase diagram utilities
# ---------------------------------------------------------------------------


def load_phase_diagram(ppd_path: Path | str):
    with open(ppd_path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# CHGNet relaxation pair
# ---------------------------------------------------------------------------


def make_chgnet_and_relaxer(stability_device: str):
    from chgnet.model import CHGNet, StructOptimizer

    if stability_device != "cpu" and not torch.cuda.is_available():
        stability_device = "cpu"
    chgnet = CHGNet.load(use_device=stability_device)
    chgnet.eval()
    relaxer = StructOptimizer(model=chgnet, use_device=stability_device)
    return chgnet, relaxer, stability_device


def make_chgnet_ase_calculator(chgnet, stability_device: str):
    # Try common constructor signatures across CHGNet versions.
    from chgnet.model.dynamics import CHGNetCalculator

    for kwargs in (
        {"model": chgnet, "use_device": stability_device},
        {"model": chgnet, "device": stability_device},
        {"use_device": stability_device},
        {"device": stability_device},
        {},
    ):
        try:
            return CHGNetCalculator(**kwargs)
        except TypeError:
            continue
    return CHGNetCalculator()


# ---------------------------------------------------------------------------
# Thermodynamic metrics helpers
# ---------------------------------------------------------------------------


def _aggregate_thermo_records(records: list[dict], tag: str) -> dict[str, float]:
    t_checked = t_success = t_failed = t_divergence = 0.0
    t_stable = t_meta = t_e_sum = 0.0
    fail_reason_totals: dict[str, float] = {}
    for rec in records:
        for k, v in rec.items():
            if not k.endswith("/thermo_checked"):
                continue
            prefix = k[: -len("/thermo_checked")]
            success = rec.get(f"{prefix}/thermo_success", 0.0)
            failed = rec.get(
                f"{prefix}/thermo_failed", max(0.0, float(v) - float(success))
            )
            divergence = rec.get(f"{prefix}/thermo_divergence", 0.0)
            stable_count = rec.get(
                f"{prefix}/thermo_stable_count",
                float(rec.get(f"{prefix}/thermo_stable_rate", 0.0)) * float(v),
            )
            meta_count = rec.get(
                f"{prefix}/thermo_metastable_count",
                float(rec.get(f"{prefix}/thermo_metastable_rate", 0.0)) * float(v),
            )
            e_mean = rec.get(f"{prefix}/thermo_e_above_hull_mean", None)
            t_checked += float(v)
            t_success += float(success)
            t_failed += float(failed)
            t_divergence += float(divergence)
            t_stable += float(stable_count)
            t_meta += float(meta_count)
            if e_mean is not None:
                t_e_sum += float(e_mean) * float(success)
            fail_prefix = f"{prefix}/thermo_fail/"
            for fail_key, fail_value in rec.items():
                if fail_key.startswith(fail_prefix):
                    suffix = fail_key[len(prefix) + 1 :]
                    fail_reason_totals[suffix] = fail_reason_totals.get(
                        suffix, 0.0
                    ) + float(fail_value)

    out: dict[str, float] = {}
    if t_checked > 0:
        out[f"{tag}/thermo_checked_total"] = float(t_checked)
        out[f"{tag}/thermo_success_total"] = float(t_success)
        out[f"{tag}/thermo_failed_total"] = float(t_failed)
        out[f"{tag}/thermo_divergence_total"] = float(t_divergence)
        out[f"{tag}/thermo_success_rate"] = float(t_success) / float(t_checked)
        out[f"{tag}/thermo_failure_rate"] = float(t_failed) / float(t_checked)
        out[f"{tag}/thermo_stable_rate"] = float(t_stable) / float(t_checked)
        out[f"{tag}/thermo_metastable_rate"] = float(t_meta) / float(t_checked)
        out[f"{tag}/thermo_stable_total"] = float(t_stable)
        out[f"{tag}/thermo_metastable_total"] = float(t_meta)
    if t_success > 0:
        out[f"{tag}/thermo_e_above_hull_mean"] = float(t_e_sum) / float(t_success)
    for fail_reason, fail_total in fail_reason_totals.items():
        out[f"{tag}/{fail_reason}"] = float(fail_total)
    return out


def collect_thermo_records(
    logger: StabilityLogger | None,
    structures: list,
    *,
    tag: str,
    step: int,
    enabled: bool,
    show_progress: bool = False,
) -> list[dict]:
    """Relax structures via the logger and return raw per-batch thermo records."""
    if logger is None or not enabled or not structures:
        return []
    cfg = logger.thermo_cfg
    if cfg is None:
        return []
    records: list[dict] = []

    def log_fn(payload, step=None, enabled=True):
        records.append({k: float(v) for k, v in payload.items()})

    orig_batch = cfg.batch_size
    iterator = range(0, len(structures), orig_batch)
    if show_progress:
        iterator = tqdm(iterator, desc=f"{tag}/thermo_relax", dynamic_ncols=True)
    for start in iterator:
        end = min(len(structures), start + orig_batch)
        cfg.batch_size = end - start
        logger.update(
            structures[start:end], tag=tag, step=step, log_fn=log_fn, enabled=True
        )
    cfg.batch_size = orig_batch
    return records


def finalize_thermo_metrics(
    records: list[dict],
    *,
    logger: StabilityLogger,
    tag: str,
    num_structures: int,
) -> dict[str, float]:
    """Aggregate raw thermo records into the metric dict (incl. backend keys)."""
    metrics = _aggregate_thermo_records(records, tag)
    if not metrics:
        metrics = {
            f"{tag}/thermo_checked_total": float(num_structures),
            f"{tag}/thermo_success_total": 0.0,
            f"{tag}/thermo_failed_total": float(num_structures),
            f"{tag}/thermo_divergence_total": 0.0,
            f"{tag}/thermo_success_rate": 0.0,
            f"{tag}/thermo_failure_rate": 1.0,
            f"{tag}/thermo_stable_rate": 0.0,
            f"{tag}/thermo_metastable_rate": 0.0,
        }

    backend = str(getattr(logger, "thermo_backend", "thermo")).strip().lower()
    checked_total = float(metrics.get(f"{tag}/thermo_checked_total", 0.0))
    success_total = float(metrics.get(f"{tag}/thermo_success_total", 0.0))
    failed_total = float(
        metrics.get(
            f"{tag}/thermo_failed_total",
            max(0.0, checked_total - success_total),
        )
    )
    divergence_total = float(metrics.get(f"{tag}/thermo_divergence_total", 0.0))
    success_rate = (
        float(metrics.get(f"{tag}/thermo_success_rate", 0.0))
        if checked_total > 0
        else 0.0
    )
    failure_rate = (
        float(metrics.get(f"{tag}/thermo_failure_rate", 0.0))
        if checked_total > 0
        else 0.0
    )
    stable_rate = float(metrics.get(f"{tag}/thermo_stable_rate", 0.0))
    metastable_rate = float(metrics.get(f"{tag}/thermo_metastable_rate", 0.0))

    metrics[f"{tag}/{backend}_stability/checked_total"] = checked_total
    metrics[f"{tag}/{backend}_stability/success_total"] = success_total
    metrics[f"{tag}/{backend}_stability/failed_total"] = failed_total
    metrics[f"{tag}/{backend}_stability/divergence_total"] = divergence_total
    metrics[f"{tag}/{backend}_stability/success_rate"] = success_rate
    metrics[f"{tag}/{backend}_stability/failure_rate"] = failure_rate
    metrics[f"{tag}/{backend}_stability/stability"] = stable_rate
    metrics[f"{tag}/{backend}_stability/metastability"] = metastable_rate

    e_key = f"{tag}/thermo_e_above_hull_mean"
    if e_key in metrics:
        metrics[f"{tag}/{backend}_stability/e_above_hull_mean"] = float(metrics[e_key])
    return metrics


def _compute_thermo_metrics(
    logger: StabilityLogger | None,
    structures: list,
    *,
    tag: str,
    step: int,
    enabled: bool,
    show_progress: bool = False,
) -> dict[str, float]:
    if logger is None or not enabled or not structures:
        return {}
    if logger.thermo_cfg is None:
        return {}
    records = collect_thermo_records(
        logger,
        structures,
        tag=tag,
        step=step,
        enabled=enabled,
        show_progress=show_progress,
    )
    return finalize_thermo_metrics(
        records, logger=logger, tag=tag, num_structures=len(structures)
    )
