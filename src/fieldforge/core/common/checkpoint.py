from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import io
import json
import math
import re
from uuid import uuid4
import warnings
from pathlib import Path
from typing import Any, Optional
import torch

from fieldforge.core.common.ema import EMA
from fieldforge.core.models.fieldforge.model import FieldForgeModel
from fieldforge.core.datasets.mp20_tokens import VZ
from fieldforge.core.models.fieldforge.type_encoding import (
    TypeEncoding,
    build_type_encoding,
    canonical_type_encoding,
)


def type_encoding_fields(encoding: TypeEncoding) -> dict[str, Any]:
    """Checkpoint the exact FP32 vectors for Z=1..max_z, excluding padding and mirage."""
    return {
        "type_encoding": encoding.name,
        "type_dim": encoding.type_dim,
        "element_codebook": encoding.snap_table.detach().cpu().clone(),
    }


def type_encoding_from_ckpt(ckpt: dict, *, expected: str | None = None) -> TypeEncoding:
    model_args = ckpt.get("model_args", {})
    mode = ckpt.get("type_encoding") or model_args.get("type_encoding") or expected or "atomic_number"
    name = canonical_type_encoding(mode)
    if expected is not None and name != canonical_type_encoding(expected):
        raise ValueError(f"Checkpoint uses type_encoding={name!r} but this run uses {expected!r}.")

    table = None
    # Earlier FieldForge training runs used type_encoding_table for the same Z-ordered rows.
    for key in ("element_codebook", "type_encoding_table"):
        if key not in ckpt:
            continue
        saved = ckpt[key]
        if not isinstance(saved, torch.Tensor) or saved.dtype != torch.float32:
            raise ValueError(f"Checkpoint {key} must be a float32 tensor.")
        saved = saved.detach().cpu()
        if table is not None and not torch.equal(table, saved):
            raise ValueError("Conflicting element_codebook and type_encoding_table in checkpoint.")
        table = saved
    if table is None:
        warnings.warn(
            f"Legacy checkpoint has no element_codebook. Rebuilding {name} locally. "
            "The resulting vectors may differ from the original training environment.",
            RuntimeWarning,
            stacklevel=2,
        )
    encoding = build_type_encoding(name, vz=VZ, codebook=table)
    dim = ckpt.get("type_dim", model_args.get("type_dim"))
    if dim is not None and int(dim) != encoding.type_dim:
        raise ValueError(f"Checkpoint type_dim={dim} conflicts with {name} ({encoding.type_dim}).")
    return encoding


def load_model_state_compat(model, state_dict: dict) -> None:
    """Load a model state_dict tolerating a missing ``cs_embed.weight``.

    Crystal-system conditioning added an ``nn.Embedding`` (``cs_embed``) to the
    model. Older checkpoints predate it, so their state_dict lacks that key.
    Since ``cs_embed`` is zero-initialized (a no-op until trained), we fill the
    missing key from the freshly-built model and then load with ``strict=True``
    so every other key remains strictly validated.
    """
    model_sd = model.state_dict()
    patched = dict(state_dict)
    if "cs_embed.weight" in model_sd and "cs_embed.weight" not in patched:
        patched["cs_embed.weight"] = model_sd["cs_embed.weight"]
    model.load_state_dict(patched, strict=True)


def load_warm_start(
    model,
    ema: Optional[EMA],
    path: str | Path | dict,
    *,
    expected_type_encoding: Optional[str] = None,
    map_location=None,
    ema_decay: float = 0.0,
) -> tuple[Optional[EMA], Optional[int]]:
    """Weights-only warm start (the SFT / fine-tuning entry, corresponding to ``--init_from``).

    Only loads the donor ckpt's ``model_state_dict`` and ``ema_state_dict`` into the
    current model; optimizer / LR schedule / step counter / RNG are left untouched -- the
    caller keeps its freshly constructed state and trains from step 0. This is distinct
    from ``--resume`` (full resume, continuing from the original step and LR phase); the
    two are mutually exclusive (``validate_args`` is the fallback guard).

    - A ``type_encoding`` mismatch is rejected outright: the encoding determines the
      embedding dimension, and a cross-encoding warm start either crashes at load time on
      a shape mismatch or silently applies the wrong decode table (see the pca_16 /
      one-hot note in item 4 of README section 4, "Metric definitions and key
      conventions"); neither should be let through.
    - When the donor has no ``ema_state_dict``, a fresh EMA is snapshotted from the
      **loaded** weights (the EMA the caller constructed before the load snapshotted
      randomly initialized weights and cannot be reused).

    Returns ``(ema, donor_step)``: ``ema`` may be a new object; the caller must overwrite
    its own with the return value.
    """
    # The training entrypoint already read the checkpoint before computing input statistics.
    ckpt = path if isinstance(path, dict) else torch.load(
        str(path), map_location=map_location, weights_only=False
    )
    ckpt_encoding = ckpt.get("type_encoding")
    if (
        expected_type_encoding is not None
        and ckpt_encoding is not None
        and canonical_type_encoding(ckpt_encoding) != canonical_type_encoding(expected_type_encoding)
    ):
        raise ValueError(
            f"init_from checkpoint uses type_encoding={ckpt_encoding!r} but this run "
            f"uses {expected_type_encoding!r}; cross-encoding warm start is invalid."
        )
    load_model_state_compat(model, ckpt["model_state_dict"])
    if ema is not None:
        if "ema_state_dict" in ckpt:
            ema.load_state_dict(ckpt["ema_state_dict"])
        else:
            ema = EMA(model, decay=ema_decay)
    donor_step = ckpt.get("step")
    del ckpt
    return ema, (int(donor_step) if donor_step is not None else None)


def build_model_from_ckpt(ckpt: dict) -> tuple[FieldForgeModel, TypeEncoding]:
    """Rebuild the model and type_encoding from the ckpt's model_args.

    This function only constructs -- the returned model has neither loaded a state_dict
    nor been moved with .to(device). The caller is responsible for the subsequent
    load_state_dict / .to(device) / .eval().

    This is the merged version of the `_build_model_from_ckpt` that eval_dng.py and
    sample.py historically each maintained on their own (their defaults were compared and
    are identical, see Step 1 of task-6-report.md). The CLI flag names are the ckpt ABI:
    the key string of every `model_args.get(key, default)` below must not be renamed.
    """
    model_args = dict(ckpt.get("model_args", {}))
    if str(model_args.get("attn_type", "mha")).strip().lower() != "mha":
        raise ValueError(
            "This codebase no longer supports simplicial attention checkpoints. "
            "The checkpoint was configured with attn_type != 'mha'."
        )
    type_encoding = type_encoding_from_ckpt(ckpt)

    model = FieldForgeModel(
        d_model=int(model_args.get("d_model", 512)),
        n_heads=int(model_args.get("n_heads", 8)),
        n_layers=int(model_args.get("n_layers", 18)),
        vz=VZ,
        type_dim=type_encoding.type_dim,
        n_freqs=int(model_args.get("coord_n_freqs", model_args.get("n_freqs", 32))),
        coord_embed_mode=str(model_args.get("coord_embed_mode", "fourier")),
        coord_rff_dim=model_args.get("coord_rff_dim", None),
        coord_rff_sigma=float(model_args.get("coord_rff_sigma", 1.0)),
        coord_pos_mode=str(model_args.get("coord_pos_mode", "fourier")),
        lattice_embed_mode=str(model_args.get("lattice_embed_mode", "mlp")),
        lattice_rff_dim=int(model_args.get("lattice_rff_dim", 256)),
        lattice_rff_sigma=float(model_args.get("lattice_rff_sigma", 5.0)),
        lattice_repr=str(model_args.get("lattice_repr", "y1")),
        dropout=float(model_args.get("dropout", 0.0)),
        attn_dropout=float(model_args.get("attn_dropout", 0.0)),
        use_distance_bias=bool(model_args.get("use_distance_bias", False)),
        use_edge_bias=bool(model_args.get("use_edge_bias", False)),
        edge_bias_n_freqs=int(model_args.get("edge_bias_n_freqs", 8)),
        edge_bias_hidden_dim=int(model_args.get("edge_bias_hidden_dim", 128)),
        edge_bias_n_rbf=int(model_args.get("edge_bias_n_rbf", 16)),
        edge_bias_rbf_max=float(model_args.get("edge_bias_rbf_max", 2.0)),
        edge_bias_fusion=str(model_args.get("edge_bias_fusion", "concat")),
        pbc_radius=int(model_args.get("pbc_radius", 1)),
        dist_slope_init=float(model_args.get("dist_slope_init", -1.0)),
        use_noise_gate=bool(model_args.get("use_noise_gate", True)),
        gem_per_layer=bool(model_args.get("gem_per_layer", False)),
        use_sandwich_norm=bool(model_args.get("use_sandwich_norm", False)),
        use_mirage_infusion=bool(model_args.get("use_mirage_infusion", False)),
    )

    return model, type_encoding


@dataclass
class _BestCandidate:
    step: int
    epoch: int
    mode: str  # "dng" or "csp"
    selection_source: str  # "primary" or "fallback"
    selector_name: str
    selector_value: float
    raw_metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class BestCkptState:
    best_primary: Optional[_BestCandidate] = None
    best_fallback: Optional[_BestCandidate] = None


BEST_CKPT_SELECTOR_CHOICES = (
    "auto",
    "legacy",
    "dng_precise_msun",
    "dng_sample_msun",
    # CSP selectors pick by pure val Match Rate (paper-aligned). The name only
    # chooses WHICH sampling tag to read (precise vs sample), never the metric.
    "csp_val_match_rate",
    "csp_precise_val_match_rate",
    "csp_sample_val_match_rate",
    # Deprecated aliases (kept so older run scripts / ckpts don't break).
    # ⚠ They now select by MR too — the "ratio" rule is gone.
    "csp_val_ratio",
    "csp_precise_val_ratio",
    "csp_sample_val_ratio",
)


def _best_ckpt_dng_order(best_ckpt_selector: str) -> list[tuple[str, str]]:
    auto = [
        ("precise_ema", "MSUN"),
        ("precise", "MSUN"),
        ("sample_ema", "MSUN"),
        ("sample", "MSUN"),
    ]
    legacy = [
        ("sample_ema", "MSUN"),
        ("sample", "MSUN"),
        ("precise_ema", "MSUN"),
        ("precise", "MSUN"),
    ]
    by_selector: dict[str, list[tuple[str, str]]] = {
        "auto": auto,
        "legacy": legacy,
        "dng_precise_msun": [("precise_ema", "MSUN"), ("precise", "MSUN")],
        "dng_sample_msun": [("sample_ema", "MSUN"), ("sample", "MSUN")],
    }
    return by_selector.get(best_ckpt_selector, auto)


def _best_ckpt_csp_tag_order(best_ckpt_selector: str) -> list[str]:
    """Which sampling tag to read the val Match Rate from.

    The selector name only picks the *source* (precise vs sample sampling); the
    *metric* is always pure val MR (paper-aligned) — see
    select_primary_candidate_from_sampling.
    """
    auto = ["sample_ema", "sample", "precise_ema", "precise"]
    precise = ["precise_ema", "precise"]
    sample = ["sample_ema", "sample"]
    by_selector = {
        "auto": auto,
        "legacy": auto,
        "csp_val_match_rate": auto,
        "csp_precise_val_match_rate": precise,
        "csp_sample_val_match_rate": sample,
        # Deprecated aliases — same tag order, but the metric is MR now.
        "csp_val_ratio": auto,
        "csp_precise_val_ratio": precise,
        "csp_sample_val_ratio": sample,
    }
    return by_selector.get(best_ckpt_selector, auto)


def _build_best_candidate(
    step: int,
    epoch: int,
    mode: str,
    selection_source: str,
    selector_name: str,
    selector_value: float,
    raw_metrics: dict[str, float],
) -> Optional[_BestCandidate]:
    if not math.isfinite(selector_value):
        return None
    return _BestCandidate(
        step=step,
        epoch=epoch,
        mode=mode,
        selection_source=selection_source,
        selector_name=selector_name,
        selector_value=selector_value,
        raw_metrics=dict(raw_metrics),
    )


def build_val_fallback_candidate(
    step: int, epoch: int, mode: str, val_loss: float
) -> Optional[_BestCandidate]:
    if not math.isfinite(val_loss):
        return None
    return _BestCandidate(
        step=step,
        epoch=epoch,
        mode=mode,
        selection_source="fallback",
        selector_name="val_loss",
        selector_value=val_loss,
        raw_metrics={"val_loss": val_loss},
    )


def select_primary_candidate_from_sampling(
    is_csp: bool,
    step: int,
    epoch: int,
    dng_payloads: Optional[dict[str, dict[str, float]]] = None,
    csp_payloads: Optional[dict[str, list[dict[str, Any]]]] = None,
    best_ckpt_selector: str = "auto",
) -> Optional[_BestCandidate]:
    if not is_csp:
        # DNG: choose the first finite candidate from a selector-specific order.
        dng_payloads = dng_payloads or {}
        metric_order = ["MSUN"]
        for tag, metric in _best_ckpt_dng_order(best_ckpt_selector):
            payload = dng_payloads.get(tag)
            if payload is None:
                continue
            val = payload.get(metric)
            if val is None or not math.isfinite(val):
                continue
            raw = {
                f"{tag}/{m}": payload[m]
                for m in metric_order
                if payload.get(m) is not None
            }
            return _build_best_candidate(
                step=step,
                epoch=epoch,
                mode="dng",
                selection_source="primary",
                selector_name=f"{tag}/{metric}",
                selector_value=val,
                raw_metrics=raw,
            )
        return None
    else:
        # CSP: pure val Match Rate, aligned with the paper (its mp20 ckpt was
        # selected by `csp_precise_val_match_rate`). MR is the SOLE criterion.
        #
        # We previously used ratio = MR / RMSE, whose argmax is not the same
        # checkpoint: a lower-MR ckpt can win purely by having a small RMSE —
        # and RMSE is averaged over *matched* samples only, so "matches few but
        # matches them precisely" inflates it. RMSE / ratio are still recorded
        # in raw_metrics for diagnostics, but they never decide the winner.
        csp_payloads = csp_payloads or {}
        for tag in _best_ckpt_csp_tag_order(best_ckpt_selector):
            entries = csp_payloads.get(tag)
            if entries is None:
                continue
            val_entry = None
            for entry in entries:
                if entry.get("csp_source_label") == "val":
                    val_entry = entry
                    break
            if val_entry is None:
                continue
            match_rate = val_entry.get("match_rate")
            if match_rate is None or not math.isfinite(match_rate):
                continue
            raw = {f"{tag}/csp_val_match_rate": match_rate}
            mean_rms = val_entry.get("mean_rms")
            if mean_rms is not None and math.isfinite(mean_rms):
                raw[f"{tag}/csp_val_mean_rms"] = mean_rms
                if mean_rms != 0.0:
                    raw[f"{tag}/csp_val_ratio"] = match_rate / mean_rms
            return _build_best_candidate(
                step=step,
                epoch=epoch,
                mode="csp",
                selection_source="primary",
                selector_name=f"{tag}/csp_val_match_rate",
                selector_value=match_rate,
                raw_metrics=raw,
            )
        return None


def _publish_checkpoint(path: Path, data, metadata: str | None = None) -> None:
    # A partially written step_*.pt must never be visible to auto-resume.
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        if isinstance(data, memoryview):
            tmp.write_bytes(data)
        else:
            torch.save(data, tmp)
        tmp.replace(path)
        if metadata is not None:
            tmp.write_text(metadata)
            tmp.replace(path.with_name("best_meta.json"))
    finally:
        tmp.unlink(missing_ok=True)


class CheckpointWriter:
    """Serialize on the training thread, overlap at most one disk write with training."""

    def __init__(self, asynchronous: bool = False):
        self.pool = ThreadPoolExecutor(max_workers=1) if asynchronous else None
        self.pending: Future | None = None

    def wait(self) -> None:
        if self.pending is not None:
            pending, self.pending = self.pending, None
            pending.result()

    def check(self) -> None:
        if self.pending is not None and self.pending.done():
            self.wait()

    def save(self, path: Path, ckpt: dict, metadata: str | None = None) -> None:
        if self.pool is None:
            _publish_checkpoint(path, ckpt, metadata)
            return
        self.wait()
        # state_dict() aliases live model, EMA and optimizer tensors. Freeze the
        # whole archive before the next update, without a second GPU copy.
        buffer = io.BytesIO()
        torch.save(ckpt, buffer)
        self.pending = self.pool.submit(_publish_checkpoint, path, buffer.getbuffer(), metadata)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.wait()
        finally:
            if self.pool is not None:
                self.pool.shutdown()


def restore_best_ckpt(ckpt_dir: Path, resume: str | Path | None, mode: str) -> BestCkptState:
    """Continue the current run's selection history without loading another model."""
    state = BestCkptState()
    if not resume or Path(resume).resolve().parent != ckpt_dir.resolve():
        return state
    meta_path = ckpt_dir / "best_meta.json"
    if not meta_path.is_file() or not (ckpt_dir / "best.pt").is_file():
        return state
    meta = json.loads(meta_path.read_text())
    if meta["mode"] != mode:
        return state
    candidate = _build_best_candidate(
        step=meta["step"], epoch=meta["epoch"], mode=mode,
        selection_source=meta["selection_source"], selector_name=meta["selector_name"],
        selector_value=meta["selector_value"], raw_metrics=meta["raw_metrics"],
    )
    if meta["selection_source"] == "primary":
        state.best_primary = candidate
    elif meta["selection_source"] == "fallback":
        state.best_fallback = candidate
    return state


def maybe_update_best_ckpt(
    state: BestCkptState,
    candidate: _BestCandidate,
    maximize: bool,
    ckpt_dir: Path,
    build_ckpt_fn,
    enabled: bool,
    writer: CheckpointWriter | None = None,
) -> bool:
    """Return True only when a new best checkpoint was saved or queued."""
    if not enabled:
        return False

    primary = candidate.selection_source != "fallback"
    prev = state.best_primary if primary else state.best_fallback
    if prev is not None:
        tol = 1e-12
        if maximize:
            improved = candidate.selector_value > prev.selector_value + tol
        else:
            improved = candidate.selector_value < prev.selector_value - tol
        if not improved:
            return False

    if not primary and state.best_primary is not None:
        state.best_fallback = candidate
        return False

    meta = asdict(candidate)
    meta["updated_at_step"] = candidate.step
    if writer is None:
        writer = CheckpointWriter()
    writer.save(ckpt_dir / "best.pt", build_ckpt_fn(candidate.step), json.dumps(meta, indent=2))
    if primary:
        state.best_primary = candidate
    else:
        state.best_fallback = candidate
    return True


def resolve_post_training_eval_ckpt(ckpt_dir: Path) -> Path | None:
    best_path = ckpt_dir / "best.pt"
    if best_path.exists():
        return best_path
    final_path = ckpt_dir / "final.pt"
    if final_path.exists():
        return final_path
    return None


_STEP_RE = re.compile(r"step_(\d+)\.pt$")


def resolve_resume(output_dir: Path, mode: str = "auto") -> Path | None:
    """Find the newest step_*.pt under ``<output_dir>/checkpoints/`` for the CLI-side auto-resume.

    Sorted by the parsed **integer** step, not lexicographically -- the original bash
    (``ls step_*.pt | sort | tail -1``) would let step_950000.pt win over step_2500000.pt
    (the lexicographic pitfall that '9' > '1'/'2'), so a training run past 1M steps that
    had not cleaned up old ckpts would silently fall back to resuming from 950k steps.

    ``mode="none"`` returns None directly (force a start from scratch, no scan at all).
    """
    if mode == "none":
        return None
    ckpt_dir = Path(output_dir) / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    candidates = [
        (int(m.group(1)), p)
        for p in ckpt_dir.glob("step_*.pt")
        if (m := _STEP_RE.search(p.name))
    ]
    return max(candidates)[1] if candidates else None
