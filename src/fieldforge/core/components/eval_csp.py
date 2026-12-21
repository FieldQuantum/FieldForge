"""
Offline CSP evaluation: load a ckpt → run CSP-K on a given split (test/val) → report Match Rate / RMSE.

Reused components:
  - eval_dng.py:             _resolve_checkpoint_path, _load_checkpoint,
    _apply_ema_state_dict, _seed_everything
  - common/checkpoint.py:    build_model_from_ckpt, load_model_state_compat
  - fieldforge.core.modules.sampler: flow_sampler, clamp_lattice_latent
  - metrics/csp.py:          RecEvalBatch  (official port of the FlowMM protocol)
  - components/runtime.py:   _safe_crystal_from_tokens

Outputs:
  - stdout: MR@K / RMSE@K
  - <output_dir>/csp_eval_<split>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from fieldforge.core.models.fieldforge.model import mod1
from fieldforge.core.modules.sampler import clamp_lattice_latent, flow_sampler
from fieldforge.core.modules.flow import legacy_frac_path
from fieldforge.core.datasets.mp20_tokens import MP20Tokens
from fieldforge.core.metrics.crystal import Crystal
from fieldforge.core.metrics.csp import RecEvalBatch
from fieldforge.core.components.runtime import _safe_crystal_from_tokens
from fieldforge.core.components.eval_dng import (
    _apply_ema_state_dict,
    _load_checkpoint,
    _resolve_checkpoint_path,
    _seed_everything,
)
from fieldforge.core.datasets.lattice_repr import lattice_latent_to_y1
from fieldforge.core.common.checkpoint import build_model_from_ckpt, load_model_state_compat


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Offline CSP evaluation: load a CSP checkpoint, sample K candidates "
            "for every test composition, and report Match Rate / RMSE @ each k."
        )
    )
    # checkpoint
    p.add_argument("--checkpoint", type=str, default="")
    # Default aligned with output_dir in configs/train/csp_mp20.yaml (the MP-20 CSP main line);
    # evaluating an MPTS-52 ckpt requires passing --ckpt or train_output_dir explicitly.
    p.add_argument("--train_output_dir", type=str, default="outputs/train_csp/FF_csp_mp20")
    p.add_argument(
        "--checkpoint_preference",
        type=str,
        default="best",
        choices=["best", "auto", "final", "step_latest", "epoch_latest"],
    )

    # data
    p.add_argument("--data_root", type=str, default=None)
    p.add_argument("--dataset_name", type=str, default=None)
    p.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val"],
        help="Which split to evaluate on. 'test' = standard CSP report; 'val' = sanity check.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap the number of compositions evaluated (0 = full split).",
    )
    p.add_argument(
        "--index_start",
        type=int,
        default=0,
        help=(
            "Start evaluating from this split index (default 0). Combine with "
            "--limit to shard a big eval across GPUs; merge shard metrics "
            "weighted by n_eval / matched counts."
        ),
    )

    # eval protocol
    p.add_argument(
        "--topk_list",
        type=int,
        nargs="+",
        default=[1, 20],
        help="best-of-k values to report. Standard CSP protocol = [1, 20].",
    )

    # sampling
    p.add_argument("--rf_num_steps", type=int, default=None)
    p.add_argument(
        "--rf_aa_coords",
        type=float,
        default=0.0,
        help=(
            "RF anti-annealing strength on the fractional-coordinate drift. "
            "0 = off (default, no behavior change). scale(t)=1+aa*t amplifies "
            "the velocity step toward the data end (t->1) to tighten geometry."
        ),
    )
    p.add_argument(
        "--rf_aa_lattice",
        type=float,
        default=0.0,
        help="RF anti-annealing strength on the lattice drift. 0 = off (default).",
    )
    p.add_argument(
        "--rf_aa_t0",
        type=float,
        default=0.0,
        help=(
            "Anti-annealing onset time: scale stays exactly 1 for t <= t0 and "
            "ramps over (t0, 1]. Default 0.0 = historical linear ramp."
        ),
    )
    p.add_argument(
        "--rf_aa_power",
        type=float,
        default=1.0,
        help=(
            "Anti-annealing ramp curvature: scale(t)=1+aa*((t-t0)/(1-t0))^power. "
            ">1 concentrates amplification at the data end. Default 1.0 = linear."
        ),
    )
    p.add_argument(
        "--rf_aa_shape",
        type=str,
        default="linear",
        choices=["linear", "karras"],
        help=(
            "Anti-annealing time shape. 'linear' (default) = our 1+aa*t ramp "
            "(shaped by --rf_aa_t0/--rf_aa_power). 'karras' = faithful port of "
            "the paper's Eq.77-78 factor: a hump that stays ~1 at the noise end, "
            "peaks near progress~0.87 and ROLLS OFF over the final steps — a "
            "shape the linear family structurally cannot express. Under 'karras' "
            "the strength knobs are --rf_aa_rho_{coords,lattice} (smaller = "
            "stronger; == 7.0 means off), NOT --rf_aa_coords."
        ),
    )
    p.add_argument(
        "--rf_aa_rho_coords",
        type=float,
        default=7.0,
        help="karras shape only: auxiliary Karras rho for coords (paper ckpt = 4.0; 7.0 = off).",
    )
    p.add_argument(
        "--rf_aa_rho_lattice",
        type=float,
        default=7.0,
        help="karras shape only: auxiliary Karras rho for lattice (paper mp20 ckpt = 0/off).",
    )
    p.add_argument(
        "--rf_aa_max_scale",
        type=float,
        default=0.0,
        help="karras shape only: optional cap on alpha (Eq.79). 0 = uncapped (paper default).",
    )
    p.add_argument(
        "--rf_stochastic_eta_frac",
        type=float,
        default=0.0,
        help=(
            "Sampling-time stochastic injection on frac coords. Noise std "
            "= eta * 4t(1-t) * sqrt(dt) per step, within [t_min, t_max]. "
            "0 = off (default, deterministic ODE — no behavior change)."
        ),
    )
    p.add_argument(
        "--rf_stochastic_eta_lat",
        type=float,
        default=0.0,
        help="Sampling-time stochastic injection on the lattice channel. 0 = off (default).",
    )
    p.add_argument(
        "--rf_stochastic_t_min",
        type=float,
        default=0.05,
        help="Lower bound of the flow-time window where stochastic injection is active.",
    )
    p.add_argument(
        "--rf_stochastic_t_max",
        type=float,
        default=0.95,
        help="Upper bound of the flow-time window where stochastic injection is active.",
    )
    p.add_argument(
        "--rf_solver",
        type=str,
        default="euler",
        choices=["euler", "heun"],
        help=(
            "RF ODE integrator. 'euler' (default, 1 model eval/step) or 'heun' "
            "(2nd-order predictor-corrector, 2 evals/step, corrector skipped on "
            "the final step). Heun doubles sampling cost."
        ),
    )
    p.add_argument(
        "--rf_readout_t",
        type=float,
        default=1.0,
        help=(
            "Early-stop / clean readout time. 1.0 (default) = integrate to the end, bitwise "
            "identical to historical behavior. For <1.0, integration stops at the first grid point "
            "with t >= this value and directly outputs the model's own clean estimate "
            "x̂1 = x_t + (1-t)·v̂ (no aa, no Heun correction). "
            "Motivation: in the late-time velocity head v̂ = x̂1 − x̂0, x̂0 is essentially fabricated "
            "(at t=0.9933 the velocity MSE = 2.1× the zero-prediction floor), and aa amplifies the "
            "whole v̂ by ~7× on the final step. Reading x̂1 directly keeps the signal without the "
            "amplifier. The velocity MSE crosses that floor at t≈0.93, so t* is worth trying at "
            "0.90 / 0.95 / 0.98."
        ),
    )
    p.add_argument(
        "--match_workers",
        type=int,
        default=1,
        help=(
            "Number of parallel processes for the StructureMatcher matching stage. 1 (default) = "
            "serial, bitwise identical to historical results. "
            "🚨 At CSP@20 this is the absolute bottleneck: mp20 needs 9045×20=180,900 matches, "
            "measured at 95%%+ of the total evaluation wall clock, while serial uses only 1 core. "
            "pymatgen is pure Python (GIL-bound) ⇒ threads are useless, and the GPU cannot help "
            "either (combinatorial search, not tensor math), so multiprocessing is the only option. "
            "Parallel results are **bitwise identical** to serial (each (i,j) match is independent, "
            "no cross-iteration state). Roughly half the idle cores is a good choice; at @1 the gain "
            "is small (matching only takes a few minutes anyway)."
        ),
    )
    p.add_argument("--sample_chunk_size", type=int, default=256)
    p.add_argument(
        "--dump_per_sample",
        action="store_true",
        help=(
            "Additionally write per_sample_<split>.json (dataset_index / n_atoms / matched / "
            "best_rms) for badcase analysis stratified by atom count. Does not affect any "
            "aggregate metric."
        ),
    )
    p.add_argument(
        "--sample_mode", type=str, default="ema", choices=["ema", "regular"]
    )
    p.add_argument("--sample_seed", type=int, default=123)
    p.add_argument("--bf16", action="store_true", default=None)
    p.add_argument("--no_bf16", dest="bf16", action="store_false")
    p.add_argument("--device", type=str, default="cuda")

    # output
    p.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Where to write csp_eval_<split>.json. Defaults to <train_output_dir>/eval_csp.",
    )

    return p


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def _build_sampler_args(model_args: dict[str, Any], cli: argparse.Namespace) -> SimpleNamespace:
    """Pack the fields that flow_sampler reads off ctx.args / args."""
    bf16 = bool(model_args.get("bf16", False)) if cli.bf16 is None else bool(cli.bf16)
    return SimpleNamespace(
        rf_num_steps=int(
            cli.rf_num_steps
            if cli.rf_num_steps is not None
            else model_args.get("rf_num_steps", 50)
        ),
        rf_time_map=str(model_args.get("rf_time_map", "identity")),
        rf_whiten=str(model_args.get("rf_whiten", "none")),
        rf_whiten_stats=model_args.get("rf_whiten_stats", None),
        rf_frac_path=(
            str(model_args["rf_frac_path"])
            if "rf_frac_path" in model_args
            else legacy_frac_path(
                model_args.get("rf_frac_flow"), model_args.get("rf_frac_metric")
            )
        ),
        rf_zero_centroid_velocity=bool(
            model_args.get("rf_zero_centroid_velocity", False)
        ),
        # rf anti-annealing + solver + stochastic injection
        # (CLI-only; defaults = no behavior change)
        rf_aa_coords=float(cli.rf_aa_coords),
        rf_aa_lattice=float(cli.rf_aa_lattice),
        rf_aa_t0=float(cli.rf_aa_t0),
        rf_aa_power=float(cli.rf_aa_power),
        rf_aa_shape=str(cli.rf_aa_shape),
        rf_aa_rho_coords=float(cli.rf_aa_rho_coords),
        rf_aa_rho_lattice=float(cli.rf_aa_rho_lattice),
        rf_aa_max_scale=float(cli.rf_aa_max_scale),
        rf_stochastic_eta_frac=float(cli.rf_stochastic_eta_frac),
        rf_stochastic_eta_lat=float(cli.rf_stochastic_eta_lat),
        rf_stochastic_t_min=float(cli.rf_stochastic_t_min),
        rf_stochastic_t_max=float(cli.rf_stochastic_t_max),
        rf_solver=str(cli.rf_solver),
        rf_readout_t=float(cli.rf_readout_t),
        # shared
        lattice_repr=str(model_args.get("lattice_repr", "y1")),
        bf16=bf16,
    )


def _sample_csp_for_indices(
    *,
    indices: list[int],
    source_ds: Any,
    model: torch.nn.Module,
    type_encoding: Any,
    sargs: SimpleNamespace,
    device: torch.device,
    seed: int,
    chunk_size: int,
) -> list[dict[str, torch.Tensor]]:
    """Generate one candidate per target index (CSP: types fixed by GT).

    Mirrors components/runtime.py:_generate_csp_items_for_indices but
    without depending on the SamplingContext dataclass.
    """
    items: list[dict[str, torch.Tensor]] = []
    generator = torch.Generator(device=device).manual_seed(int(seed))
    autocast_dtype = torch.bfloat16 if sargs.bf16 else None

    with torch.no_grad():
        for start in tqdm(
            range(0, len(indices), chunk_size),
            desc=f"sample seed={seed}",
            leave=False,
            dynamic_ncols=True,
        ):
            end = min(start + chunk_size, len(indices))
            batch_idx = indices[start:end]
            batch_items = [source_ds[i] for i in batch_idx]

            a0_chunk = torch.stack([item["A0"] for item in batch_items]).to(device)
            pad_mask_chunk = (
                torch.stack([item["pad_mask"] for item in batch_items])
                .to(device)
                .bool()
            )
            fixed_atom_types = type_encoding.encode_from_A0(
                a0=a0_chunk, pad_mask=pad_mask_chunk
            )

            samples = flow_sampler(
                model=model,
                pad_mask=pad_mask_chunk,
                type_dim=type_encoding.type_dim,
                num_steps=sargs.rf_num_steps,
                fixed_atom_types=fixed_atom_types,
                lattice_repr=sargs.lattice_repr,
                autocast_dtype=autocast_dtype,
                generator=generator,
                time_map=sargs.rf_time_map,
                whiten_mode=sargs.rf_whiten,
                whiten_stats=sargs.rf_whiten_stats,
                frac_path=sargs.rf_frac_path,
                zero_centroid_velocity=sargs.rf_zero_centroid_velocity,
                stochastic_eta_frac=sargs.rf_stochastic_eta_frac,
                stochastic_eta_lat=sargs.rf_stochastic_eta_lat,
                stochastic_t_min=sargs.rf_stochastic_t_min,
                stochastic_t_max=sargs.rf_stochastic_t_max,
                aa_coords=sargs.rf_aa_coords,
                aa_lattice=sargs.rf_aa_lattice,
                aa_t0=sargs.rf_aa_t0,
                aa_power=sargs.rf_aa_power,
                aa_shape=sargs.rf_aa_shape,
                aa_rho_coords=sargs.rf_aa_rho_coords,
                aa_rho_lattice=sargs.rf_aa_rho_lattice,
                aa_max_scale=sargs.rf_aa_max_scale,
                solver=sargs.rf_solver,
                readout_t=sargs.rf_readout_t,
            )

            pad_mask_cpu = pad_mask_chunk.to("cpu")
            real_mask = ~pad_mask_cpu
            atom_idx = torch.stack([item["A0"] for item in batch_items]).to("cpu")
            atom_idx = torch.where(real_mask, atom_idx, torch.zeros_like(atom_idx))

            frac_coords = mod1(samples["frac"].detach().cpu() + 0.5).clamp(0.0, 1.0)
            frac_coords = torch.where(
                real_mask[..., None], frac_coords, torch.zeros_like(frac_coords)
            )
            lattice_latent = clamp_lattice_latent(
                samples["lat"].detach().cpu(), sargs.lattice_repr
            )
            lattice = lattice_latent_to_y1(
                lattice_latent, lattice_repr=sargs.lattice_repr
            )
            lattice = clamp_lattice_latent(lattice, lattice_repr="y1")

            for i in range(atom_idx.shape[0]):
                items.append(
                    {
                        "A0": atom_idx[i],
                        "F1": frac_coords[i],
                        "Y1": lattice[i],
                        "pad_mask": pad_mask_cpu[i],
                    }
                )

    return items


def main(args: argparse.Namespace | None = None) -> int:
    cli = args if args is not None else parse_args()

    # ---- 1. Load ckpt + build model ----
    ckpt_path = _resolve_checkpoint_path(
        checkpoint=cli.checkpoint,
        train_output_dir=cli.train_output_dir,
        preference=cli.checkpoint_preference,
    )
    print(f"[ckpt] loading {ckpt_path}")
    ckpt = _load_checkpoint(ckpt_path)

    # CSP mode sanity check.
    model_args = dict(ckpt.get("model_args", {}))
    if not bool(model_args.get("csp", False)):
        print(
            "[warn] checkpoint was trained with --csp=False (DNG mode). "
            "This script will still run but CSP eval on a non-CSP model is meaningless."
        )

    use_cuda = torch.cuda.is_available() and str(cli.device).startswith("cuda")
    device = torch.device(cli.device if use_cuda else "cpu")
    model, type_encoding = build_model_from_ckpt(ckpt)
    model = model.to(device)
    model_state = ckpt.get("model_state_dict", None)
    if model_state is None:
        raise KeyError("Checkpoint does not contain model_state_dict.")
    load_model_state_compat(model, model_state)
    model.eval()

    # EMA
    if cli.sample_mode == "ema":
        ema_state = ckpt.get("ema_state_dict", None)
        if ema_state is not None:
            _apply_ema_state_dict(model, ema_state)
            print("[ckpt] using EMA weights")
        else:
            print("[ckpt] EMA state not found; falling back to regular weights")
    else:
        print("[ckpt] using regular weights")

    sargs = _build_sampler_args(model_args, cli)
    print(
        f"[sampler] rf_num_steps={sargs.rf_num_steps} "
        f"bf16={sargs.bf16} lattice_repr={sargs.lattice_repr}"
    )

    # ---- 2. Load split ----
    data_root = str(
        cli.data_root
        if cli.data_root is not None
        else model_args.get("data_root", "data/mp20")
    )
    nmax = int(model_args.get("nmax", 20))
    split_ds = MP20Tokens(
        root=data_root,
        augment_translate=False,
        split=cli.split,
        nmax=nmax,
    )
    n_total = len(split_ds)
    idx_start = max(0, int(cli.index_start))
    if idx_start >= n_total:
        raise ValueError(f"--index_start {idx_start} >= split size {n_total}")
    idx_end = n_total if cli.limit <= 0 else min(idx_start + cli.limit, n_total)
    indices = list(range(idx_start, idx_end))
    n_eval = len(indices)
    print(
        f"[data] {data_root} split={cli.split} total={n_total} "
        f"evaluating={n_eval} (indices [{idx_start}, {idx_end}))"
    )

    # ---- 3. Build GT crystals ----
    gt_crys: list[Crystal] = [
        _safe_crystal_from_tokens(split_ds[i], i) for i in indices
    ]

    # ---- 4. Sample K candidate sets ----
    topk_list = sorted(set(int(k) for k in cli.topk_list))
    if min(topk_list) < 1:
        raise ValueError("--topk_list values must be >= 1")
    k_max = max(topk_list)
    print(f"[eval] topk_list={topk_list} → sampling {k_max} candidates per target")

    _seed_everything(cli.sample_seed)
    chunk_size = max(1, int(cli.sample_chunk_size))
    pred_topk_batches: list[list[Crystal]] = []
    sample_t0 = time.time()
    for k_idx in range(k_max):
        seed = int(cli.sample_seed) + k_idx * 1000003
        items_k = _sample_csp_for_indices(
            indices=indices,
            source_ds=split_ds,
            model=model,
            type_encoding=type_encoding,
            sargs=sargs,
            device=device,
            seed=seed,
            chunk_size=chunk_size,
        )
        pred_topk_batches.append(
            [_safe_crystal_from_tokens(item, i) for i, item in enumerate(items_k)]
        )
        print(
            f"[sample] candidate {k_idx + 1}/{k_max} done "
            f"(elapsed {time.time() - sample_t0:.1f}s)"
        )

    # ---- 5. Run RecEvalBatch ----
    n_match_workers = max(1, int(getattr(cli, "match_workers", 1)))
    print(
        f"[match] running StructureMatcher (stol=0.5, angle_tol=10, ltol=0.3) "
        f"× {len(pred_topk_batches)} candidates × {len(gt_crys)} targets "
        f"= {len(pred_topk_batches) * len(gt_crys)} matches, workers={n_match_workers} …"
    )
    rec = RecEvalBatch(pred_topk_batches, gt_crys)
    rec._compute_all_rms(n_workers=n_match_workers)
    metrics: dict[str, float] = {}
    for k in topk_list:
        m = rec.get_match_rate_and_rms_for_k(k)
        metrics[f"top{k}_match_rate"] = float(m["match_rate"])
        metrics[f"top{k}_mean_rms"] = (
            float("nan") if not np.isfinite(m["rms_dist"]) else float(m["rms_dist"])
        )

    # ---- 6. Print + dump ----
    print("\n===== CSP EVAL =====")
    print(f"checkpoint:  {ckpt_path}")
    print(f"split:       {cli.split} ({n_eval}/{n_total})")
    print("protocol:    StructureMatcher(stol=0.5, angle_tol=10°, ltol=0.3)")
    for k in topk_list:
        mr = metrics[f"top{k}_match_rate"]
        rms = metrics[f"top{k}_mean_rms"]
        rms_str = "nan" if not np.isfinite(rms) else f"{rms:.6f}"
        print(f"  CSP@{k:<3d}  Match Rate = {mr:.4f}   RMSE = {rms_str}")

    out_dir = (
        Path(cli.output_dir)
        if cli.output_dir
        else Path(cli.train_output_dir) / "eval_csp"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"csp_eval_{cli.split}.json"
    payload = {
        "checkpoint": str(ckpt_path),
        "split": cli.split,
        "n_total": n_total,
        "n_eval": n_eval,
        "index_start": idx_start,
        "topk_list": topk_list,
        "sample_seed": int(cli.sample_seed),
        "sample_mode": cli.sample_mode,
        "sampler": {
            "rf_num_steps": sargs.rf_num_steps,
            "rf_aa_coords": sargs.rf_aa_coords,
            "rf_aa_lattice": sargs.rf_aa_lattice,
            "rf_aa_t0": sargs.rf_aa_t0,
            "rf_aa_power": sargs.rf_aa_power,
            "rf_aa_shape": sargs.rf_aa_shape,
            "rf_aa_rho_coords": sargs.rf_aa_rho_coords,
            "rf_aa_rho_lattice": sargs.rf_aa_rho_lattice,
            "rf_aa_max_scale": sargs.rf_aa_max_scale,
            "rf_stochastic_eta_frac": sargs.rf_stochastic_eta_frac,
            "rf_stochastic_eta_lat": sargs.rf_stochastic_eta_lat,
            "rf_stochastic_t_min": sargs.rf_stochastic_t_min,
            "rf_stochastic_t_max": sargs.rf_stochastic_t_max,
            "rf_solver": sargs.rf_solver,
            "rf_readout_t": sargs.rf_readout_t,
            "lattice_repr": sargs.lattice_repr,
            "bf16": sargs.bf16,
        },
        "metrics": metrics,
    }

    # ---- 6b. Optional per-sample dump (stratified badcase analysis; affects none of the metrics above) ----
    if getattr(cli, "dump_per_sample", False):
        # rec.all_rms_dis: (k_max, n_eval); NaN = that candidate did not match
        rms_mat = np.asarray(rec.all_rms_dis, dtype=np.float64)
        finite = np.isfinite(rms_mat)
        matched = finite.any(axis=0)  # whether matched under top-k_max
        safe = np.where(finite, rms_mat, np.inf)
        best_rms = safe.min(axis=0)
        n_atoms = [int((~split_ds[i]["pad_mask"]).sum()) for i in indices]
        per_sample = {
            "dataset_index": [int(i) for i in indices],
            "n_atoms": n_atoms,
            "matched": [bool(x) for x in matched],
            "best_rms": [
                (None if not np.isfinite(v) else float(v)) for v in best_rms
            ],
        }
        ps_path = out_dir / f"per_sample_{cli.split}.json"
        ps_path.write_text(json.dumps(per_sample))
        print(f"[done] wrote {ps_path}  (n={len(n_atoms)})")

    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[done] wrote {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
