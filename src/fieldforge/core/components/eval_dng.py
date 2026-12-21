from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from fieldforge.core.datasets.mp20_tokens import MP20Tokens
from fieldforge.core.models.fieldforge.model import mod1
from fieldforge.core.modules.sampler import clamp_lattice_latent as _clamp_lattice_latent, flow_sampler
from fieldforge.core.modules.flow import legacy_frac_path
from fieldforge.core.metrics.dng import (
    collect_constructed_structures,
    compute_evaluator_metrics,
    compute_novelty_metrics,
    compute_structure_stats_metrics,
    compute_sun_msun_intersection,
    float_or_nan,
)
from fieldforge.core.calculate.relax import _compute_thermo_metrics
from fieldforge.core.metrics.uniqueness_novelty import compute_uniqueness_novelty
from fieldforge.core.datasets.lattice_repr import lattice_latent_to_y1
from fieldforge.core.common.checkpoint import build_model_from_ckpt, load_model_state_compat
from fieldforge.core.datasets.statistics import (
    compute_allowed_elements as _compute_allowed_elements,
    dataset_to_structures as _dataset_to_structures,
)
from fieldforge.core.calculate.hull import StabilityLogger, ThermoResources, _ThermoConfig


def _reference_structures(root: str, split: str, nmax: int):
    dataset = MP20Tokens(root=root, augment_translate=False, split=split, nmax=nmax)
    return _dataset_to_structures(dataset)


class EvaluationResources(ThermoResources):
    """Share the training and validation references across a sequence of seeds."""

    def __init__(self) -> None:
        super().__init__()
        self.references = lru_cache(maxsize=2)(_reference_structures)


def _seed_everything(seed: int) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Older torch versions do not support weights_only.
        return torch.load(path, map_location="cpu")


def _resolve_checkpoint_path(checkpoint: str, train_output_dir: str, preference: str) -> Path:
    if checkpoint:
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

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


def _cfg_value(cli_val: Any, model_args: dict[str, Any], key: str, default: Any) -> Any:
    if isinstance(cli_val, str) and cli_val == "":
        cli_val = None
    if cli_val is not None:
        return cli_val
    if key in model_args:
        return model_args[key]
    return default


def _apply_ema_state_dict(model: torch.nn.Module, ema_state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in ema_state:
                src = ema_state[name].to(device=param.device, dtype=param.dtype)
                param.copy_(src)


def _sample_num_atoms(
    *,
    bsz: int,
    nmax: int,
    strategy: str,
    fixed_num_atoms: int | None,
    count_probs: torch.Tensor | None,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    if strategy == "fixed":
        if fixed_num_atoms is None:
            raise ValueError("--fixed_num_atoms is required when --atom_count_strategy=fixed.")
        if not (1 <= int(fixed_num_atoms) <= int(nmax)):
            raise ValueError(
                f"fixed_num_atoms must be in [1, nmax={nmax}], got {fixed_num_atoms}."
            )
        return torch.full((bsz,), int(fixed_num_atoms), device=device, dtype=torch.long)

    if count_probs is None:
        raise ValueError("Empirical atom-count sampling requires count_probs.")
    draw = torch.multinomial(
        count_probs.to(device=device, dtype=torch.float32),
        num_samples=bsz,
        replacement=True,
        generator=generator,
    )
    return draw + 1


def _build_count_distribution(dataset, nmax: int) -> torch.Tensor:
    counts = torch.zeros(nmax + 1, dtype=torch.float64)
    for i in range(len(dataset)):
        n = int(dataset[i]["num_atoms"])
        if 1 <= n <= nmax:
            counts[n] += 1
    if counts[1:].sum() == 0:
        raise ValueError("No valid num_atoms found for count distribution.")
    return counts[1:] / counts[1:].sum()


def _print_final_metrics(metrics: dict[str, float]) -> None:
    print("\n===== FINAL SAMPLE METRICS =====")
    for key in sorted(metrics):
        val = metrics[key]
        if not math.isfinite(val):
            print(f"{key}: nan")
        elif abs(val) >= 1e4 or (0 < abs(val) < 1e-4):
            print(f"{key}: {val:.6e}")
        else:
            print(f"{key}: {val:.6f}")


def _collect_sun_structures(
    un_structs: list,
    *,
    logger: "StabilityLogger",
    relax_steps: int,
    ehull_method: str,
) -> list[tuple[Any, float]]:
    """Relax UN structures; return (relaxed_struct, e_above_hull) for stable ones (ehull <= 0)."""
    from fieldforge.core.calculate.hull import (
        compute_e_above_hull_mp2020_like,
        compute_e_above_hull_uncorrected,
    )

    stable: list[tuple[Any, float]] = []
    for struct in tqdm(un_structs, desc="sun/thermo_relax", dynamic_ncols=True):
        try:
            relaxation = logger._thermo_relaxer.relax(struct, steps=relax_steps, verbose=False)
        except Exception:
            continue
        hull_struct = relaxation["final_structure"]
        e_total = float(relaxation["trajectory"].energies[-1])
        if ehull_method == "mp2020_like":
            e_val, fail = compute_e_above_hull_mp2020_like(
                logger._thermo_ppd,
                hull_struct,
                e_total,
                mp2020_compat=logger._thermo_mp2020_compat,
            )
        else:
            e_val, fail = compute_e_above_hull_uncorrected(
                logger._thermo_ppd, hull_struct, e_total
            )
        if fail is not None or e_val is None:
            continue
        if float(e_val) <= 0.0:
            stable.append((hull_struct, float(e_val)))
    return stable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load a FieldForge checkpoint, sample structures, and compute "
            "diagnostics + generation metrics."
        )
    )
    # Default aligned with output_dir in configs/train/dng.yaml: after running the DNG recipe shipped
    # with the repo, evaluation works without --ckpt. Keep in sync when changing output_dir in dng.yaml.
    parser.add_argument("--train_output_dir", type=str, default="outputs/train_dng/dng_FF")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument(
        "--checkpoint_preference",
        type=str,
        default="auto",
        choices=["auto", "best", "final", "step_latest", "epoch_latest"],
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--nmax", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--sample_chunk_size", type=int, default=256)
    parser.add_argument("--sample_seed", type=int, default=None)
    parser.add_argument(
        "--rf_num_steps",
        type=int,
        default=None,
        help="RF Euler steps; overrides ckpt model_args['rf_num_steps'].",
    )
    parser.add_argument("--rf_stochastic_eta_type", type=float, default=0.0, help="Small RF sampler noise multiplier for type state.")
    parser.add_argument("--rf_stochastic_eta_frac", type=float, default=0.0, help="Small RF sampler noise multiplier for fractional coordinate state.")
    parser.add_argument("--rf_stochastic_eta_lat", type=float, default=0.0, help="Small RF sampler noise multiplier for lattice state.")
    parser.add_argument("--rf_stochastic_t_min", type=float, default=0.05, help="Min RF t for small stochastic sampler noise.")
    parser.add_argument("--rf_stochastic_t_max", type=float, default=0.95, help="Max RF t for small stochastic sampler noise.")
    # RF anti-annealing + solver (same names and defaults as components/eval_csp.py;
    # all off by default → zero regression)
    parser.add_argument("--rf_aa_coords", type=float, default=0.0, help="RF anti-annealing strength on frac-coord drift; scale(t)=1+aa*t. 0 = off.")
    parser.add_argument("--rf_aa_lattice", type=float, default=0.0, help="RF anti-annealing strength on lattice drift. 0 = off.")
    parser.add_argument("--rf_aa_t0", type=float, default=0.0, help="Anti-annealing onset time (scale==1 for t<=t0). 0 = linear ramp.")
    parser.add_argument("--rf_aa_power", type=float, default=1.0, help="Anti-annealing ramp curvature; 1.0 = linear.")
    parser.add_argument("--rf_aa_shape", type=str, default="linear", choices=["linear", "karras"], help="'linear' = 1+aa*t ramp; 'karras' = paper Eq.77-78 hump (strength via --rf_aa_rho_*).")
    parser.add_argument("--rf_aa_rho_coords", type=float, default=7.0, help="karras shape only: aux Karras rho for coords (smaller = stronger; 7.0 = off).")
    parser.add_argument("--rf_aa_rho_lattice", type=float, default=7.0, help="karras shape only: aux Karras rho for lattice (7.0 = off).")
    parser.add_argument("--rf_aa_max_scale", type=float, default=0.0, help="karras shape only: optional alpha cap (0 = uncapped).")
    parser.add_argument("--rf_solver", type=str, default="euler", choices=["euler", "heun"], help="RF ODE integrator; heun = 2 evals/step (2x sampling cost).")
    parser.add_argument(
        "--cs_conditioning",
        type=str,
        default="off",
        choices=["off", "crystal_system"],
        help="Sample with crystal-system conditioning (only meaningful for cs-trained ckpts).",
    )
    parser.add_argument("--sample_mode", type=str, default="ema", choices=["ema", "regular"])
    parser.add_argument("--atom_count_strategy", type=str, default=None, choices=["empirical", "fixed"])
    parser.add_argument("--fixed_num_atoms", type=int, default=None)
    parser.add_argument("--sample_novelty_limit", type=int, default=None)
    parser.add_argument("--eval_jobs", type=int, default=8)
    parser.add_argument("--bf16", action="store_true")

    parser.add_argument(
        "--compute_novelty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute uniqueness/novelty/UN metrics.",
    )
    parser.add_argument(
        "--compute_wasserstein",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute Wasserstein distribution distances against reference set.",
    )
    parser.add_argument(
        "--compute_structure_stats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute extra aggregate structure stats and invalid-reason counts.",
    )

    parser.add_argument("--report_dir", type=str, default="")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--save_samples_pt", action="store_true")
    parser.add_argument(
        "--save_sun_samples",
        action="store_true",
        help=(
            "Save stable-unique-novel (SUN) structures as CIF files. "
            "Requires --compute_novelty and --thermo_count > 0."
        ),
    )
    parser.add_argument(
        "--save_all_relaxed",
        action="store_true",
        help=(
            "Save every successfully relaxed thermo-pool structure as CIF. "
            "Requires --thermo_count > 0."
        ),
    )
    parser.add_argument(
        "--save_per_struct_ehull",
        action="store_true",
        help=(
            "Dump per-structure e_above_hull + composition/geometry to "
            "per_struct_ehull.json for metastable badcase analysis. "
            "Requires --thermo_count > 0."
        ),
    )

    parser.add_argument(
        "--thermo_count",
        type=int,
        default=0,
        help=(
            "Optional number of generated structures to run thermo relaxation on. "
            "0 disables thermo metrics."
        ),
    )
    parser.add_argument("--thermo_stability_batch", type=int, default=None)
    parser.add_argument("--thermo_relax_steps", type=int, default=None)
    parser.add_argument("--thermo_stability_device", type=str, default=None)
    parser.add_argument("--thermo_mlip", type=str, default=None, choices=["chgnet", "nequip"])
    parser.add_argument(
        "--thermo_ehull_method",
        type=str,
        default=None,
        choices=["uncorrected", "mp2020_like"],
    )
    parser.add_argument("--thermo_ppd_mp", type=str, default=None)
    parser.add_argument("--nequip_compile_path", type=str, default=None)
    parser.add_argument(
        "--nequip_relax_mode",
        type=str,
        default=None,
        choices=["sequential", "batch"],
    )
    parser.add_argument("--nequip_optimizer", type=str, default=None)
    parser.add_argument("--nequip_cell_filter", type=str, default=None)
    parser.add_argument("--nequip_fmax", type=float, default=None)
    parser.add_argument("--nequip_max_force_abort", type=float, default=None)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def main(
    args: argparse.Namespace | None = None, *, resources: EvaluationResources | None = None
) -> int:
    if args is None:
        args = parse_args()

    ckpt_path = _resolve_checkpoint_path(
        checkpoint=args.checkpoint,
        train_output_dir=args.train_output_dir,
        preference=args.checkpoint_preference,
    )
    ckpt = _load_checkpoint(ckpt_path)
    model, type_encoding = build_model_from_ckpt(ckpt)
    model_args = dict(ckpt.get("model_args", {}))
    model_state = ckpt.get("model_state_dict", None)
    if model_state is None:
        raise KeyError("Checkpoint does not contain model_state_dict.")
    load_model_state_compat(model, model_state)
    model.eval()

    dataset_name = str(
        args.dataset_name
        if args.dataset_name is not None
        else model_args.get(
            "metrics_dataset_name",
            _cfg_value(None, model_args, "dataset_name", "alex_mp20"),
        )
    )
    data_root = str(
        args.data_root
        if args.data_root is not None
        else model_args.get(
            "metrics_data_root",
            _cfg_value(None, model_args, "data_root", "data/alex_mp20"),
        )
    )
    nmax = int(_cfg_value(args.nmax, model_args, "nmax", 20))
    sample_seed = int(_cfg_value(args.sample_seed, model_args, "sample_seed", 123))
    atom_count_strategy = str(
        _cfg_value(args.atom_count_strategy, model_args, "atom_count_strategy", "empirical")
    ).lower()
    use_mirage_infusion = bool(model_args.get("use_mirage_infusion", False))
    if use_mirage_infusion:
        # MiAd: variable N emerges via the post-decode reduce step; skip the
        # empirical N draw and always start with Nm tokens. Override the
        # CLI / ckpt atom_count_strategy so the rest of this script doesn't
        # try to fall back to its own count distribution.
        atom_count_strategy = "mirage"
    lattice_repr = str(_cfg_value(None, model_args, "lattice_repr", "y1"))

    rf_num_steps = int(
        args.rf_num_steps
        if args.rf_num_steps is not None
        else model_args.get("rf_num_steps", 50)
    )
    rf_time_map = str(model_args.get("rf_time_map", "identity"))
    rf_whiten = str(model_args.get("rf_whiten", "none"))
    rf_whiten_stats = model_args.get("rf_whiten_stats", None)
    if "rf_frac_path" in model_args:
        rf_frac_path = str(model_args["rf_frac_path"])
    else:
        rf_frac_path = legacy_frac_path(
            model_args.get("rf_frac_flow"), model_args.get("rf_frac_metric")
        )
    rf_zero_centroid_velocity = bool(
        model_args.get("rf_zero_centroid_velocity", False)
    )


    _seed_everything(sample_seed)
    use_cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    device = torch.device(args.device if use_cuda else "cpu")
    model = model.to(device)

    if args.sample_mode == "ema":
        ema_state = ckpt.get("ema_state_dict", None)
        if ema_state is not None:
            _apply_ema_state_dict(model, ema_state)
            print("[ckpt] Using EMA weights for sampling.")
        else:
            print("[ckpt] EMA state not found; falling back to regular model weights.")
    else:
        print("[ckpt] Using regular model weights for sampling.")

    train_split = "train" if (Path(data_root) / "raw" / "train.csv").exists() else "all"
    val_split = "val" if (Path(data_root) / "raw" / "val.csv").exists() else train_split
    ds_train_aug = MP20Tokens(
        root=data_root,
        augment_translate=True,
        split=train_split,
        nmax=nmax,
    )
    resources = resources or EvaluationResources()
    novelty_ref_structs = resources.references(data_root, train_split, nmax) if args.compute_novelty else []
    ref_structs = resources.references(data_root, val_split, nmax)
    print(
        f"[data] dataset={dataset_name} train_split={train_split} val_split={val_split} "
        f"train={len(ds_train_aug)} val={len(ref_structs)} nmax={nmax}"
    )

    train_allowed_mask = _compute_allowed_elements(ds_train_aug)
    count_probs = None
    if atom_count_strategy == "empirical":
        count_probs = _build_count_distribution(ds_train_aug, nmax=nmax)


    generator = torch.Generator(device=device)
    generator.manual_seed(sample_seed)
    autocast_dtype = torch.bfloat16 if args.bf16 else None

    num_samples = int(args.num_samples)
    chunk_size = max(1, int(args.sample_chunk_size))
    sample_items: list[dict[str, torch.Tensor]] = []
    print(
        f"[sample] Starting sampling: num_samples={num_samples}, chunk_size={chunk_size}, "
        f"num_steps={rf_num_steps}, seed={sample_seed}"
    )

    with torch.no_grad():
        for start in tqdm(range(0, num_samples, chunk_size), desc="sampling", dynamic_ncols=True):
            end = min(start + chunk_size, num_samples)
            bsz = end - start

            if use_mirage_infusion:
                num_atoms = torch.full((bsz,), nmax, device=device, dtype=torch.long)
                pad_mask = torch.zeros((bsz, nmax), device=device, dtype=torch.bool)
            else:
                num_atoms = _sample_num_atoms(
                    bsz=bsz,
                    nmax=nmax,
                    strategy=atom_count_strategy,
                    fixed_num_atoms=args.fixed_num_atoms,
                    count_probs=count_probs,
                    device=device,
                    generator=generator,
                )
                arange = torch.arange(nmax, device=device)[None, :]
                pad_mask = arange >= num_atoms[:, None]

            cs_chunk = None
            if str(args.cs_conditioning) != "off":
                from fieldforge.core.datasets.crystal_system import sample_crystal_systems

                cs_chunk = sample_crystal_systems(
                    pad_mask.shape[0], generator=generator, device=device
                )
            samples = flow_sampler(
                model=model,
                pad_mask=pad_mask,
                type_dim=type_encoding.type_dim,
                num_steps=rf_num_steps,
                fixed_atom_types=None,
                lattice_repr=lattice_repr,
                autocast_dtype=autocast_dtype,
                generator=generator,
                time_map=rf_time_map,
                whiten_mode=rf_whiten,
                whiten_stats=rf_whiten_stats,
                frac_path=rf_frac_path,
                stochastic_eta_type=float(args.rf_stochastic_eta_type),
                stochastic_eta_frac=float(args.rf_stochastic_eta_frac),
                stochastic_eta_lat=float(args.rf_stochastic_eta_lat),
                stochastic_t_min=float(args.rf_stochastic_t_min),
                stochastic_t_max=float(args.rf_stochastic_t_max),
                aa_coords=float(args.rf_aa_coords),
                aa_lattice=float(args.rf_aa_lattice),
                aa_t0=float(args.rf_aa_t0),
                aa_power=float(args.rf_aa_power),
                aa_shape=str(args.rf_aa_shape),
                aa_rho_coords=float(args.rf_aa_rho_coords),
                aa_rho_lattice=float(args.rf_aa_rho_lattice),
                aa_max_scale=float(args.rf_aa_max_scale),
                solver=str(args.rf_solver),
                zero_centroid_velocity=rf_zero_centroid_velocity,
                cs=cs_chunk,
            )

            pad_mask_cpu = pad_mask.to("cpu")
            if use_mirage_infusion:
                mirage_emb = model.mirage_embedding.detach().cpu()
                atom_idx = type_encoding.decode_logits_with_mirage(
                    type_logits=samples["type"].detach().cpu(),
                    mirage_embedding=mirage_emb,
                    allowed_mask=train_allowed_mask,
                )
                # MiAd reduce step: positions decoded to 0 become the new padding.
                pad_mask_cpu = atom_idx == 0
            else:
                atom_idx = type_encoding.decode_logits_to_A0(
                    type_logits=samples["type"].detach().cpu(),
                    pad_mask=pad_mask_cpu,
                    allowed_mask=train_allowed_mask,
                )
            real_mask_cpu = ~pad_mask_cpu
            atom_idx = torch.where(real_mask_cpu, atom_idx, torch.zeros_like(atom_idx))

            frac_coords = mod1(samples["frac"].detach().cpu() + 0.5).clamp(0.0, 1.0)
            frac_coords = torch.where(
                real_mask_cpu[..., None], frac_coords, torch.zeros_like(frac_coords)
            )

            lattice_latent = _clamp_lattice_latent(
                samples["lat"].detach().cpu(), lattice_repr=lattice_repr
            )
            lattice = lattice_latent_to_y1(lattice_latent, lattice_repr=lattice_repr)
            lattice = _clamp_lattice_latent(lattice, lattice_repr="y1")

            for i in range(bsz):
                sample_items.append(
                    {
                        "A0": atom_idx[i],
                        "F1": frac_coords[i],
                        "Y1": lattice[i],
                        "pad_mask": pad_mask_cpu[i],
                    }
                )

    print(f"[sample] Finished sampling. generated={len(sample_items)}")

    metrics_out: dict[str, float] = {}
    metrics_out["summary/num_samples_requested"] = float(num_samples)

    metrics_out["summary/num_samples_generated"] = float(len(sample_items))

    evaluator_result = compute_evaluator_metrics(
        sample_items,
        limit=len(sample_items),
        ref_structs=ref_structs or [],
        sample_seed=sample_seed,
        include_wasserstein=bool(args.compute_wasserstein),
        wasserstein_max_samples=10000,
    )
    if evaluator_result.valid_rate is not None:
        metrics_out["valid_rate"] = float_or_nan(evaluator_result.valid_rate)
    if evaluator_result.comp_valid_rate is not None:
        metrics_out["comp_valid_rate"] = float_or_nan(evaluator_result.comp_valid_rate)
    if evaluator_result.struct_valid_rate is not None:
        metrics_out["struct_valid_rate"] = float_or_nan(
            evaluator_result.struct_valid_rate
        )
    if args.compute_wasserstein and evaluator_result.dist_metrics:
        print("[eval] Computing Wasserstein distribution metrics.")
        for key, val in evaluator_result.dist_metrics.items():
            metrics_out[key] = float_or_nan(val)

    novelty_metrics: dict[str, Any] = {}
    if args.compute_novelty:
        print("[eval] Computing novelty metrics.")
        novelty_result = compute_novelty_metrics(
            sample_items,
            novelty_ref_structs,
            limit=len(sample_items),
            minimum_nary=1,
        )
        novelty_metrics = novelty_result.novelty_metrics
        if novelty_result.unique_rate is not None:
            metrics_out["unique_rate"] = float_or_nan(novelty_result.unique_rate)
        if novelty_result.novel_rate is not None:
            metrics_out["novel_rate"] = float_or_nan(novelty_result.novel_rate)
        if novelty_result.un_rate is not None:
            metrics_out["un_rate"] = float_or_nan(novelty_result.un_rate)

    if args.compute_structure_stats:
        print("[eval] Computing aggregate structure stats.")
        stats_result = compute_structure_stats_metrics(
            sample_items,
            total_count=len(sample_items),
            include_summary_stats=True,
        )
        for key, val in stats_result.metrics.items():
            metrics_out[f"structure_stats/{key}"] = float_or_nan(val)

    _sun_structs: list[tuple[Any, float]] = []
    logger: StabilityLogger | None = None
    sun_definition: str | None = None
    if int(args.thermo_count) > 0:
        # Single metric definition (finalized 2026-07-23): relaxation pool = the first thermo_count
        # constructible structures; U/N for SUN/MSUN are **recomputed separately on the post-relaxation
        # pool** (in-pool deduplication + novelty against the training set), not borrowed from the
        # full-batch UN labels — the pool is self-contained, numerator and denominator come from the
        # same population, and this matches the LeMat philosophy (U/N computed on the submitted
        # relaxed structures). Top-level unique/novel/un_rate remain full-batch generation-side
        # metrics; the two definitions are never mixed.
        thermo_count = min(int(args.thermo_count), len(sample_items))
        thermo_structs = collect_constructed_structures(
            sample_items,
            pred_crys_list=evaluator_result.pred_crys_list,
            count=thermo_count,
        )
        print(
            f"[eval] Thermo on {len(thermo_structs)} structures (first-N "
            f"constructed); SUN/MSUN = intersection on relaxed pool / relaxed total."
        )

        if thermo_structs:
            thermo_cfg = _ThermoConfig(
                batch_size=int(
                    _cfg_value(
                        args.thermo_stability_batch,
                        model_args,
                        "thermo_stability_batch",
                        32,
                    )
                ),
                relax_steps=int(
                    _cfg_value(args.thermo_relax_steps, model_args, "thermo_relax_steps", 200)
                ),
                ppd_path=str(
                    _cfg_value(
                        args.thermo_ppd_mp,
                        model_args,
                        "thermo_ppd_mp",
                        "data/mp20/hull/2023-02-07-ppd-mp.pkl",
                    )
                ),
                device=str(
                    _cfg_value(
                        args.thermo_stability_device,
                        model_args,
                        "thermo_stability_device",
                        "cuda",
                    )
                ),
                ehull_method=str(
                    _cfg_value(
                        args.thermo_ehull_method,
                        model_args,
                        "thermo_ehull_method",
                        "uncorrected",
                    )
                ),
                mlip=str(_cfg_value(args.thermo_mlip, model_args, "thermo_mlip", "chgnet")),
                nequip_compile_path=str(
                    _cfg_value(
                        args.nequip_compile_path,
                        model_args,
                        "nequip_compile_path",
                        "",
                    )
                ),
                nequip_relax_mode=str(
                    _cfg_value(
                        args.nequip_relax_mode,
                        model_args,
                        "nequip_relax_mode",
                        "sequential",
                    )
                ),
                nequip_optimizer=str(
                    _cfg_value(args.nequip_optimizer, model_args, "nequip_optimizer", "FIRE")
                ),
                nequip_cell_filter=str(
                    _cfg_value(args.nequip_cell_filter, model_args, "nequip_cell_filter", "none")
                ),
                nequip_fmax=float(_cfg_value(args.nequip_fmax, model_args, "nequip_fmax", 0.01)),
                nequip_max_force_abort=float(
                    _cfg_value(
                        args.nequip_max_force_abort,
                        model_args,
                        "nequip_max_force_abort",
                        1e6,
                    )
                ),
            )
            logger = StabilityLogger(gamma_cfg=None, thermo_cfg=thermo_cfg, resources=resources)
            # SUN needs the post-relaxation structures + per-structure verdicts (record_relaxation
            # appends to both buffers in lockstep → naturally the same order; a failed relaxation is
            # absent from both, so alignment always holds); the save_* flags only control whether
            # they are written to disk, the buffers themselves are always on.
            logger._thermo_relaxed_buffer = []
            logger._thermo_per_struct = []

            thermo_metrics = _compute_thermo_metrics(
                logger,
                thermo_structs,
                tag="eval",
                step=0,
                enabled=True,
                show_progress=True,
            )
            for key, val in thermo_metrics.items():
                metrics_out[key] = float_or_nan(val)

            # True-intersection SUN/MSUN: U/N are **recomputed separately on the post-relaxation pool**
            # (in-pool deduplication + novelty against the training set), numerator and denominator
            # from the same population; failed relaxations count as unstable in the denominator.
            relaxed_pool = list(logger._thermo_relaxed_buffer)
            pool_records = list(logger._thermo_per_struct)
            sun_summary: dict[str, float] = {}
            if not novelty_ref_structs:
                print(
                    "[eval] WARNING: no novelty reference (--no-compute_novelty)"
                    " — thermo rates only, SUN/MSUN skipped."
                )
            elif len(relaxed_pool) != len(pool_records):
                print(
                    f"[eval] WARNING: relaxed buffer ({len(relaxed_pool)}) != "
                    f"per-struct records ({len(pool_records)}) — SUN skipped."
                )
            elif relaxed_pool:
                print(
                    f"[eval] Recomputing U/N on the relaxed pool "
                    f"({len(relaxed_pool)} structures)."
                )
                pool_nov = compute_uniqueness_novelty(
                    relaxed_pool,
                    novelty_ref_structs,
                    minimum_nary=1,
                )
                un_by_pos = [False] * len(relaxed_pool)
                for k, flag in zip(pool_nov["kept_indices"], pool_nov["is_un"]):
                    un_by_pos[k] = bool(flag)
                n_meta_un = sum(
                    1
                    for rec, un in zip(pool_records, un_by_pos)
                    if un and rec.get("metastable")
                )
                n_stable_un = sum(
                    1
                    for rec, un in zip(pool_records, un_by_pos)
                    if un and rec.get("stable")
                )
                relaxed_total = float(
                    thermo_metrics.get(
                        "eval/thermo_checked_total", float(len(thermo_structs))
                    )
                )
                sun_summary = compute_sun_msun_intersection(
                    un_stable_total=float(n_stable_un),
                    un_metastable_total=float(n_meta_un),
                    relaxed_total=relaxed_total,
                )
                sun_definition = "relaxed_pool_intersection"
                metrics_out["eval_relaxed_pool/un_rate"] = float_or_nan(
                    pool_nov["un_rate"]
                )
                metrics_out["eval_relaxed_pool/unique_rate"] = float_or_nan(
                    pool_nov["unique_rate"]
                )
                metrics_out["eval_relaxed_pool/novel_rate"] = float_or_nan(
                    pool_nov["novel_rate"]
                )
                metrics_out["eval_relaxed_pool/n_relaxed_ok"] = float(
                    len(relaxed_pool)
                )
                metrics_out["eval_relaxed_pool/n_metastable_and_un"] = float(
                    n_meta_un
                )
                metrics_out["eval_relaxed_pool/n_stable_and_un"] = float(
                    n_stable_un
                )
                print(
                    "[eval] SUN/MSUN = count(S∧U∧N on relaxed pool) / relaxed total."
                )

            for key, val in sun_summary.items():
                metrics_out[key] = float_or_nan(val)
            if args.save_sun_samples and novelty_metrics.get("un_structs"):
                un_candidates = novelty_metrics["un_structs"]
                print(
                    f"[eval] Relaxing {len(un_candidates)} UN structures to find SUN samples."
                )
                _sun_structs = _collect_sun_structures(
                    un_candidates,
                    logger=logger,
                    relax_steps=thermo_cfg.relax_steps,
                    ehull_method=logger._thermo_ehull_method,
                )
                metrics_out["sun_count"] = float(len(_sun_structs))
                print(f"[eval] Found {len(_sun_structs)} SUN structures.")
        else:
            print("[eval] No constructed structures available for thermo metrics.")

    run_name = str(args.run_name).strip()
    if not run_name:
        run_name = f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    base_report_dir = Path(args.report_dir) if args.report_dir else (Path(args.train_output_dir) / "eval_reports")
    report_dir = base_report_dir / run_name
    report_dir.mkdir(parents=True, exist_ok=True)

    if _sun_structs:
        sun_dir = report_dir / "sun_samples"
        sun_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        for i, (struct, e_above) in enumerate(_sun_structs):
            cif_name = f"sun_{i:04d}.cif"
            struct.to(filename=str(sun_dir / cif_name), fmt="cif")
            manifest.append({
                "file": cif_name,
                "formula": struct.formula,
                "e_above_hull": e_above,
            })
        (sun_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[save] {len(_sun_structs)} SUN CIFs → {sun_dir}")

    if args.save_all_relaxed and logger is not None and logger._thermo_relaxed_buffer:
        relaxed_dir = report_dir / "relaxed_samples"
        relaxed_dir.mkdir(parents=True, exist_ok=True)
        relaxed_buf = logger._thermo_relaxed_buffer
        for i, struct in enumerate(relaxed_buf):
            struct.to(filename=str(relaxed_dir / f"relaxed_{i:04d}.cif"), fmt="cif")
        print(f"[save] {len(relaxed_buf)} relaxed CIFs → {relaxed_dir}")

    if args.save_per_struct_ehull and logger is not None and logger._thermo_per_struct:
        per_struct_json = report_dir / "per_struct_ehull.json"
        per_struct_json.write_text(json.dumps(logger._thermo_per_struct, indent=2))
        print(f"[save] {len(logger._thermo_per_struct)} per-struct e_above_hull → {per_struct_json}")

    report = {
        "meta": {
            "run_name": run_name,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_step": int(ckpt.get("step", -1)),
            "dataset_name": dataset_name,
            "data_root": data_root,
            "nmax": nmax,
            "sample_mode": args.sample_mode,
            "num_samples": num_samples,
            "sample_chunk_size": chunk_size,
            "rf_num_steps": rf_num_steps,
            "rf_time_map": rf_time_map,
            "rf_whiten": rf_whiten,
            "rf_frac_path": rf_frac_path,
            "rf_stochastic_eta_type": float(args.rf_stochastic_eta_type),
            "rf_stochastic_eta_frac": float(args.rf_stochastic_eta_frac),
            "rf_stochastic_eta_lat": float(args.rf_stochastic_eta_lat),
            "rf_stochastic_t_min": float(args.rf_stochastic_t_min),
            "rf_stochastic_t_max": float(args.rf_stochastic_t_max),
            "rf_solver": str(args.rf_solver),
            "rf_aa_coords": float(args.rf_aa_coords),
            "rf_aa_lattice": float(args.rf_aa_lattice),
            "rf_aa_t0": float(args.rf_aa_t0),
            "rf_aa_power": float(args.rf_aa_power),
            "rf_aa_shape": str(args.rf_aa_shape),
            "rf_aa_rho_coords": float(args.rf_aa_rho_coords),
            "rf_aa_rho_lattice": float(args.rf_aa_rho_lattice),
            "rf_aa_max_scale": float(args.rf_aa_max_scale),
            "sample_seed": sample_seed,
            "compute_novelty_metrics": bool(args.compute_novelty),
            "compute_wasserstein": bool(args.compute_wasserstein),
            "thermo_count": int(args.thermo_count),
            # SUN/MSUN metric definition: relaxed_pool_intersection = U/N recomputed separately on the
            # post-relaxation pool, count satisfying S∧U∧N ÷ total relaxed / None (not computed).
            # Historical metrics.json without this field used an old definition (UN conditional
            # decomposition or independent product); "intersection" (generation-side UN-label version)
            # exists only in a handful of runs from 2026-07-22~23.
            "sun_definition": sun_definition,
        },
        "metrics": {k: float(v) for k, v in metrics_out.items()},
    }
    metrics_json = report_dir / "metrics.json"
    metrics_json.write_text(json.dumps(report, indent=2))

    if args.save_samples_pt:
        samples_pt = report_dir / "samples.pt"
        torch.save(sample_items, samples_pt)
        print(f"[save] Sample tensors: {samples_pt}")

    print(f"[save] Metrics JSON: {metrics_json}")
    _print_final_metrics(report["metrics"])

    return 0


if __name__ == "__main__":
    sys.exit(main())
