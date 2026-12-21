"""Reproducibility helpers for GRPO training.

The helpers in this module are deliberately independent of the FieldForge model
so they can be unit-tested on CPU and reused by later RL entrypoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch


TRAINING_STATE_VERSION = 1

# These fields change where/how long a continuation runs, but do not change an
# already-recorded optimizer update.  Every scientific argument remains strict.
RESUME_MUTABLE_ARGS = frozenset(
    {
        "ckpt_every",
        "ckpt_iters",
        "max_iters",
        "output_dir",
        "resume",
        "resume_allow_provenance_mismatch",
        "save_training_state",
        "training_state_every",
        "heartbeat_file",
        "smoke",
    }
)

# Optional checkpoint-only fields added after training-state v1 shipped.  A v1
# state created before these CLI arguments existed is equivalent to their
# disabled/default values.  Any non-default request still fails the strict
# scientific-argument comparison, which prevents inventing missing selection
# history midway through a run.
RESUME_COMPAT_DEFAULT_ARGS: dict[str, Any] = {
    "reuse_policy_forward": False,
    "compile_blocks": False,
    "fused_adamw": False,
    "save_best_checkpoints": "false",
    "best_checkpoint_ema_span": 5,
    "best_checkpoint_top_k": 3,
    "best_checkpoint_min_iter_gap": 5,
    # Guard options preserve resume-argument compatibility with pre-guard states.
    # Source provenance still changes and requires explicit acknowledgement.
    "reward_guard_min_volume": 1.0e-3,
    "reward_guard_min_volume_per_atom": 1.0e-3,
    "reward_guard_min_singular_value": 1.0e-3,
    "reward_guard_max_condition_number": 1.0e6,
    "reward_guard_min_normalized_gram_det": 1.0e-8,
    "outer_lr_schedule": "constant",
    "lr_stage_boundaries": "200,250",
    "lr_stage_values": "1e-4,3e-5,1e-5",
    "lr_peak": 1e-4,
    "lr_peak_iter": 210,
    "lr_end": 1e-5,
    "lr_adaptive_min": 1e-5,
    "lr_adaptive_max": 1e-4,
    "lr_adaptive_late_cap": 3e-5,
    "lr_adaptive_late_iter": 250,
    "lr_adaptive_cooldown": 10,
}


def sha256_file(path: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(repo_root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def collect_execution_provenance(
    *,
    repo_root: str | Path,
    base_checkpoint: str | Path,
    source_files: Iterable[str | Path],
    device: torch.device,
) -> dict[str, Any]:
    """Collect stable code/environment/base identifiers for a run manifest."""

    root = Path(repo_root).resolve()
    source_hashes: dict[str, str] = {}
    for source in source_files:
        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = root / source_path
        source_path = source_path.resolve()
        try:
            label = str(source_path.relative_to(root))
        except ValueError:
            label = str(source_path)
        source_hashes[label] = sha256_file(source_path)

    status = _git_output(root, "status", "--short")
    status_digest = hashlib.sha256((status or "").encode("utf-8")).hexdigest()

    cuda_device: dict[str, Any] | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        cuda_device = {
            "index": int(index),
            "name": props.name,
            "capability": list(torch.cuda.get_device_capability(index)),
            "total_memory": int(props.total_memory),
        }

    deterministic = {
        "algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
        "warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        "cudnn_deterministic": bool(
            getattr(torch.backends.cudnn, "deterministic", False)
        ),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }

    return {
        "base_checkpoint": str(Path(base_checkpoint)),
        "base_checkpoint_sha256": sha256_file(base_checkpoint),
        "git_head": _git_output(root, "rev-parse", "HEAD"),
        "git_status_sha256": status_digest,
        "git_dirty": bool(status),
        "source_sha256": source_hashes,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": (
                int(torch.backends.cudnn.version())
                if torch.backends.cudnn.is_available()
                else None
            ),
            "cuda_device": cuda_device,
        },
        "deterministic": deterministic,
    }


def provenance_identity(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Return fields that must match for an exact continuation."""

    return {
        "base_checkpoint_sha256": provenance.get("base_checkpoint_sha256"),
        "source_sha256": provenance.get("source_sha256"),
        "environment": provenance.get("environment"),
        "deterministic": provenance.get("deterministic"),
    }


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(cuda_state)


def validate_resume_args(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    mutable: frozenset[str] = RESUME_MUTABLE_ARGS,
) -> None:
    differences: list[str] = []
    for key in sorted(set(saved) | set(current)):
        if key in mutable:
            continue
        fallback = RESUME_COMPAT_DEFAULT_ARGS.get(key, "<MISSING>")
        old = saved.get(key, fallback)
        new = current.get(key, fallback)
        if old != new:
            differences.append(f"{key}: saved={old!r} current={new!r}")
    if differences:
        joined = "\n  ".join(differences)
        raise ValueError(f"resume scientific arguments differ:\n  {joined}")


@torch.no_grad()
def tensor_fingerprint(tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """A lightweight numeric fingerprint that does not copy full tensors to CPU."""

    channels: dict[str, dict[str, float | int]] = {}
    total_count = 0
    total_sum = 0.0
    total_square_sum = 0.0
    for name in sorted(tensors):
        tensor = tensors[name].detach()
        count = int(tensor.numel())
        value_sum = float(tensor.double().sum().cpu().item())
        square_sum = float(tensor.double().square().sum().cpu().item())
        channels[name] = {
            "count": count,
            "sum": value_sum,
            "square_sum": square_sum,
        }
        total_count += count
        total_sum += value_sum
        total_square_sum += square_sum
    return {
        "count": total_count,
        "sum": total_sum,
        "square_sum": total_square_sum,
        "channels": channels,
    }


def model_fingerprint(model: torch.nn.Module) -> dict[str, Any]:
    return tensor_fingerprint(dict(model.named_parameters()))


def numpy_fingerprint(values: np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return {
        "count": int(array.size),
        "finite_count": int(finite.size),
        "sum": float(finite.sum()) if finite.size else 0.0,
        "square_sum": float(np.square(finite).sum()) if finite.size else 0.0,
    }


def atomic_torch_save(payload: Mapping[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(target)


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
