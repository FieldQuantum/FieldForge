from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from fieldforge.core.common.checkpoint import (
    build_model_from_ckpt as build_core_model_from_ckpt,
    load_model_state_compat,
)
from fieldforge.core.models.fieldforge.model import FieldForgeModel
from fieldforge.core.models.fieldforge.type_encoding import TypeEncoding


SampleMode = str


def normalize_model_args_compat(model_args: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy rectified-flow sampling metadata without mutation.

    Older RF checkpoints may omit ``objective`` and ``sample_num_steps`` while
    still recording ``rf_num_steps``. Infer only those two compatibility fields
    and preserve every explicit value.
    """
    normalized = dict(model_args)
    if "objective" not in normalized and "rf_num_steps" in normalized:
        normalized["objective"] = "rflow"
    if "sample_num_steps" not in normalized and "rf_num_steps" in normalized:
        normalized["sample_num_steps"] = normalized["rf_num_steps"]
    return normalized


def _reject_removed_model_options(model_args: dict[str, Any]) -> None:
    """Refuse checkpoints that need architecture branches FieldForge core removed.

    The policy is a ``fieldforge.core`` ``FieldForgeModel``. Checkpoints trained
    with the EDM objective, the ``ltri`` lattice representation, GEM type-pair /
    Cartesian-Fourier features or a non-direct coordinate head cannot be
    represented by it; failing here names the option instead of surfacing later
    as an opaque strict-load key mismatch.
    """
    removed = []
    objective = str(model_args.get("objective") or "rflow").strip().lower()
    if objective != "rflow":
        removed.append(f"objective={objective!r}")
    lattice_repr = str(model_args.get("lattice_repr", "y1"))
    if lattice_repr != "y1":
        removed.append(f"lattice_repr={lattice_repr!r}")
    coord_head_mode = str(model_args.get("coord_head_mode", "direct"))
    if coord_head_mode != "direct":
        removed.append(f"coord_head_mode={coord_head_mode!r}")
    for flag in ("gem_use_type_pair", "gem_use_cart_fourier"):
        if bool(model_args.get(flag, False)):
            removed.append(f"{flag}=True")
    if removed:
        raise ValueError(
            "Checkpoint requires model options that FieldForge core no longer "
            "supports: " + ", ".join(removed)
        )


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    ckpt_path = Path(path)
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location="cpu")


def resolve_checkpoint_path(checkpoint: str, train_output_dir: str, preference: str) -> Path:
    if checkpoint:
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    if not train_output_dir:
        raise ValueError("Provide either --checkpoint or --train_output_dir.")

    ckpt_dir = Path(train_output_dir) / "checkpoints"
    if preference == "auto":
        names = ["best.pt", "final.pt", "step_latest.pt", "epoch_latest.pt"]
    else:
        names = [f"{preference}.pt"]
    for name in names:
        path = ckpt_dir / name
        if path.exists():
            return path
    looked = ", ".join(str(ckpt_dir / n) for n in names)
    raise FileNotFoundError(f"Could not resolve checkpoint. Looked at: {looked}")


def apply_ema_state_dict(
    model: torch.nn.Module,
    ema_state: dict[str, torch.Tensor] | None,
    *,
    require: bool = False,
) -> bool:
    if ema_state is None:
        if require:
            raise KeyError("sample_mode='ema' requested but checkpoint has no ema_state_dict.")
        return False
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in ema_state:
                src = ema_state[name].to(device=param.device, dtype=param.dtype)
                param.copy_(src)
    return True


def build_model_from_ckpt(
    *,
    ckpt: dict[str, Any],
    device: torch.device,
    sample_mode: SampleMode = "regular",
    require_ema: bool = False,
    eval_mode: bool = True,
) -> tuple[FieldForgeModel, dict[str, Any]]:
    """Preserve the two-value API for callers that only need the network."""
    model, args, _ = build_model_with_encoding_from_ckpt(
        ckpt=ckpt, device=device, sample_mode=sample_mode,
        require_ema=require_ema, eval_mode=eval_mode,
    )
    return model, args


def build_model_with_encoding_from_ckpt(
    *,
    ckpt: dict[str, Any],
    device: torch.device,
    sample_mode: SampleMode = "regular",
    require_ema: bool = False,
    eval_mode: bool = True,
) -> tuple[FieldForgeModel, dict[str, Any], TypeEncoding]:
    if sample_mode not in {"regular", "ema"}:
        raise ValueError(f"Unsupported sample_mode: {sample_mode}")

    model_args = normalize_model_args_compat(dict(ckpt.get("model_args", {})))
    _reject_removed_model_options(model_args)
    model, encoding = build_core_model_from_ckpt({**ckpt, "model_args": model_args})
    model = model.to(device)

    model_state = ckpt.get("model_state_dict", None)
    if model_state is None:
        raise KeyError("Checkpoint does not contain model_state_dict.")
    load_model_state_compat(model, model_state)

    if sample_mode == "ema":
        apply_ema_state_dict(model, ckpt.get("ema_state_dict", None), require=require_ema)
    if eval_mode:
        model.eval()
    return model, model_args, encoding
