from __future__ import annotations

import argparse
import copy
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml



def _normalize_topk_list(values: list[int]) -> list[int]:
    if not values:
        return []
    out = sorted({int(v) for v in values})
    if any(v <= 0 for v in out):
        raise ValueError("csp_precise_topk_list values must be positive integers.")
    return out


def _compute_topk_target_count(total_targets: int, requested_targets: int) -> int:
    total_targets = max(0, int(total_targets))
    requested_targets = int(requested_targets)
    if requested_targets <= 0:
        return 0
    return min(total_targets, requested_targets)

def build_parser() -> argparse.ArgumentParser:
    # Local import: this one pulls in torch + the full set of model definitions (about
    # 50 seconds). Keeping it inside the function body means the three fieldforge paths
    # that do not need torch at all (resolve / table / download) do not pay that startup
    # cost. See the notes on the load_config family at the bottom of the module.
    from fieldforge.core.common.checkpoint import BEST_CKPT_SELECTOR_CHOICES

    parser = argparse.ArgumentParser(
        description="Rectified-Flow crystal generation training with the Subatomic transformer."
    )
    # Data
    parser.add_argument("--data_root", type=str, default="data/mp20")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="mp20",
        choices=["mp20", "mpts_52", "alex_mp20", "custom"],
        help="Dataset preset used for defaults/logging.",
    )
    parser.add_argument(
        "--metrics_data_root",
        type=str,
        default=None,
        help=(
            "Optional dataset root used only for evaluation references "
            "(novelty/UN/SUN/MSUN/Wasserstein/reference metrics). "
            "Default: use --data_root."
        ),
    )
    parser.add_argument(
        "--metrics_dataset_name",
        type=str,
        default=None,
        choices=["mp20", "mpts_52", "alex_mp20", "custom"],
        help=(
            "Optional dataset preset used only for evaluation references. "
            "Default: use --dataset_name."
        ),
    )
    parser.add_argument(
        "--nmax",
        type=int,
        default=None,
        help="Max atoms per structure. Defaults by dataset_name (mp20=20, mpts_52=52, alex_mp20=20).",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Global training seed for python/numpy/torch and dataloader workers.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic training ops where supported (can be slower).",
    )
    # Model
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=18)
    parser.add_argument(
        "--type_encoding",
        type=str,
        default="atomic_number",
        choices=[
            "atomic_number",
            "subatomic_tokenizer_raw",
            "subatomic_tokenizer_pca",
            "subatomic_tokenizer_pca_8",
            "subatomic_tokenizer_pca_16",
            "subatomic_tokenizer_pca_24",
        ],
        help=(
            "Atom-type encoding mode: direct atomic-number channels, "
            "subatomic_tokenizer_raw, or the PCA-compressed subatomic tokenizer "
            "family. The shorthand subatomic_tokenizer_pca resolves to "
            "subatomic_tokenizer_pca_24."
        ),
    )
    parser.add_argument(
        "--use_distance_bias",
        action="store_true",
        help="Enable distance-based attention bias in the Transformer trunk.",
    )
    parser.add_argument(
        "--use_edge_bias",
        action="store_true",
        help=(
            "Enable learned edge-conditioned attention bias from minimum-image "
            "fractional displacements + lattice metric features."
        ),
    )
    parser.add_argument(
        "--edge_bias_n_freqs",
        type=int,
        default=8,
        help="Number of sinusoidal frequencies per coordinate axis for edge-bias features.",
    )
    parser.add_argument(
        "--edge_bias_hidden_dim",
        type=int,
        default=128,
        help="Hidden dimension of the edge-bias MLP.",
    )
    parser.add_argument(
        "--edge_bias_n_rbf",
        type=int,
        default=16,
        help="Number of RBF channels used for normalized-distance edge-bias features.",
    )
    parser.add_argument(
        "--edge_bias_rbf_max",
        type=float,
        default=2.0,
        help="Maximum normalized distance center for edge-bias RBF features.",
    )
    parser.add_argument(
        "--edge_bias_fusion",
        type=str,
        default="concat",
        choices=["concat", "film", "metric"],
        help=(
            "How GEM fuses pair geometry with lattice/time context. "
            "'concat' preserves the upstream Crystalite edge MLP (pre-GEM behaviour); "
            "'film' uses lattice + GEM sigma to FiLM-modulate pair features; "
            "'metric' replaces lattice concat with Fourier(Δr_cart_norm), "
            "feeding cart displacement Δr = L^T · Δf directly as pair features."
        ),
    )
    parser.add_argument(
        "--pbc_radius",
        type=int,
        default=1,
        choices=[1, 2],
        help=(
            "Minimum-image translation radius per lattice axis when computing geometry bias "
            "(r=1 uses 27 offsets; r=2 uses 125)."
        ),
    )
    parser.add_argument(
        "--dist_slope_init",
        type=float,
        default=-1.0,
        help="Initial distance-prior slope for GEM (implemented via monotone -softplus).",
    )
    parser.add_argument(
        "--use_noise_gate",
        dest="use_noise_gate",
        action="store_true",
        help="Enable sigma-dependent gating for GEM bias.",
    )
    parser.add_argument(
        "--no_noise_gate",
        dest="use_noise_gate",
        action="store_false",
        help="Disable sigma-dependent gating for GEM bias.",
    )
    parser.set_defaults(use_noise_gate=True)
    parser.add_argument(
        "--gem_per_layer",
        action="store_true",
        help="Use a separate GEM module per transformer block (more expressive, higher compute).",
    )
    parser.add_argument(
        "--use_sandwich_norm",
        action="store_true",
        help=(
            "Enable sandwich-norm (NormFormer / CogView): insert an additional "
            "LayerNorm after the attention output and after the MLP output, "
            "before the gated residual add. Stabilises deep / long training "
            "without changing the AdaLN pre-norm path."
        ),
    )
    parser.add_argument(
        "--use_mirage_infusion",
        action="store_true",
        help=(
            "Enable MiAd-style mirage_infusion (Okhotin et al. 2025, arXiv "
            "2511.14426). Padding positions (A0=0) are reinterpreted as a "
            "learnable mirage atom class instead of being masked out: their "
            "fractional coords are uniformly resampled per epoch, the type "
            "loss covers all Nm tokens (including mirage→mirage_embedding), "
            "the frac/collision losses still only cover real atoms, and at "
            "sampling time positions decoded as mirage are dropped to give "
            "variable atom count per crystal. Currently requires non-CSP and "
            "--type_encoding subatomic_tokenizer_pca_16."
        ),
    )
    parser.add_argument(
        "--coord_n_freqs",
        "--n_freqs",
        dest="coord_n_freqs",
        type=int,
        default=32,
        help="Number of deterministic coordinate Fourier frequencies when --coord_embed_mode=fourier.",
    )
    parser.add_argument(
        "--coord_embed_mode",
        type=str,
        default="fourier",
        choices=["rff", "fourier"],
        help="Coordinate embedding type: random Fourier features (rff) or deterministic Fourier.",
    )
    parser.add_argument(
        "--coord_pos_mode",
        type=str,
        default="fourier",
        choices=["fourier", "rope"],
        help=(
            "Atom position encoding. 'fourier' (default, mainline): additive "
            "Fourier coordinate embedding. 'rope': drop the additive embedding "
            "and inject position via coordinate 3D-RoPE in attention q/k. GEM "
            "(--use_distance_bias/--use_edge_bias) is orthogonal and unchanged."
        ),
    )
    parser.add_argument(
        "--coord_rff_dim",
        type=int,
        default=256,
        help="Dimension of random Fourier feature projection (defaults to n_freqs when omitted).",
    )
    parser.add_argument(
        "--coord_rff_sigma",
        type=float,
        default=1.0,
        help="Stddev for RFF projection matrix.",
    )
    parser.add_argument(
        "--lattice_embed_mode",
        type=str,
        default="rff",
        choices=["mlp", "rff"],
        help="Lattice embedding type: legacy MLP or random Fourier features.",
    )
    parser.add_argument(
        "--lattice_repr",
        type=str,
        default="y1",
        choices=["y1"],
        help=(
            "Internal lattice latent representation: 'y1' = [log lengths, "
            "cos angles]. Kept as a single-choice option because it is part of the ckpt "
            "ABI (a key of ckpt['model_args']); the former 'ltri' (lower-triangular "
            "matrix parameterization) diverged in practice and has been removed."
        ),
    )
    parser.add_argument(
        "--lattice_rff_dim",
        type=int,
        default=256,
        help="Dimension of random Fourier feature projection for lattice embedding.",
    )
    parser.add_argument(
        "--lattice_rff_sigma",
        type=float,
        default=5.0,
        help="Stddev for lattice RFF projection matrix.",
    )
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--attn_dropout", type=float, default=0.0)
    # Optim
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr_warmup_steps", type=int, default=1000)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--resume", type=str, default=None, help="path to checkpoint to resume training from")
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help=(
            "path to checkpoint for a weights-only warm start (SFT / finetune): "
            "loads model weights + EMA shadow, keeps a fresh optimizer / LR schedule, "
            "starts from step 0. Mutually exclusive with --resume. The metric "
            "reference set should stay the full pretraining corpus "
            "(--metrics_data_root) when training on a filtered subset."
        ),
    )
    # Logging / eval
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--val_every", type=int, default=500)
    parser.add_argument("--val_batches", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wandb_project", type=str, default="fieldforge")
    parser.add_argument("--wandb_name", type=str, default="mp20_edm")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--output_dir", type=str, default="outputs/train_dng")
    # Sampling
    parser.add_argument(
        "--sample_frequency",
        type=int,
        default=50000,
        help="Step interval for sampling/metrics (0 to disable).",
    )
    parser.add_argument("--sample_vis_count", type=int, default=10)
    parser.add_argument(
        "--sample_count",
        type=int,
        default=10000,
        help="Number of samples used for metrics/eval.",
    )
    parser.add_argument("--sample_seed", type=int, default=123)
    parser.add_argument(
        "--sample_mode",
        type=str,
        default="ema",
        choices=["regular", "ema", "both"],
        help="Which weights to use for sampling/precise eval: ema (default), regular, or both.",
    )
    parser.add_argument(
        "--sample_chunk_size",
        type=int,
        default=0,
        help="Optional chunk size for sampling to reduce peak GPU memory. 0 disables chunking.",
    )
    parser.add_argument(
        "--sample_novelty_limit",
        type=int,
        default=0,
        help=(
            "Max structures used for the novelty reference train split "
            "(0 or negative = full reference train set)."
        ),
    )
    parser.add_argument(
        "--thermo_stability_check",
        action="store_true",
        help="Compute MLIP + hull thermo stability metrics during sampling.",
    )
    parser.add_argument(
        "--thermo_ppd_mp",
        type=Path,
        default=Path("data/mp20/hull/2023-02-07-ppd-mp.pkl"),
        help="Patched MP pickle (PatchedPhaseDiagram) for thermo stability.",
    )
    parser.add_argument(
        "--thermo_ehull_method",
        type=str,
        default="uncorrected",
        choices=["uncorrected", "mp2020_like"],
        help=(
            "How to compute e_above_hull for thermo stability. "
            "'uncorrected' uses (E_total/atom - hull_energy_per_atom), "
            "'mp2020_like' applies MP2020 compatibility corrections first."
        ),
    )
    parser.add_argument("--thermo_stability_device", type=str, default="cuda")
    parser.add_argument(
        "--thermo_mlip",
        type=str,
        default="chgnet",
        choices=["chgnet", "nequip"],
        help="MLIP backend for thermo stability checks.",
    )
    parser.add_argument(
        "--nequip_compile_path",
        type=str,
        default="data/mlip/nequip/*.nequip.pt2",
        help=(
            "Path, directory, or glob for compiled NequIP AOT artifacts "
            "(`.nequip.pt2`). Used when --thermo_mlip nequip."
        ),
    )
    parser.add_argument(
        "--nequip_relax_mode",
        type=str,
        default="sequential",
        choices=["sequential", "batch"],
        help=(
            "NequIP relax mode for thermo checks. "
            "'batch' uses the TorchSim batched relaxer."
        ),
    )
    parser.add_argument(
        "--nequip_optimizer",
        type=str,
        default="FIRE",
        choices=["FIRE", "LBFGS", "BFGS", "BFGSLineSearch", "LBFGSLineSearch"],
        help="ASE optimizer for NequIP relaxations.",
    )
    parser.add_argument(
        "--nequip_cell_filter",
        type=str,
        default="none",
        choices=["none", "frechet", "exp"],
        help="Optional ASE cell filter for NequIP relaxations.",
    )
    parser.add_argument(
        "--nequip_fmax",
        type=float,
        default=0.01,
        help="Force convergence criterion (eV/A) for NequIP relaxations.",
    )
    parser.add_argument(
        "--nequip_max_force_abort",
        type=float,
        default=1e6,
        help="Abort NequIP relaxation if max force exceeds this threshold.",
    )
    parser.add_argument("--thermo_stability_batch", type=int, default=32)
    parser.add_argument("--thermo_relax_steps", type=int, default=200)
    parser.add_argument(
        "--thermo_stability_count",
        type=int,
        default=0,
        help="Number of samples for thermo stability (0 uses metrics_count). Ignored when --sun_k > 0.",
    )
    parser.add_argument(
        "--no_thermo_before_steps",
        type=int,
        default=90000,
        help="Skip thermo stability / SUN/MSUN logging until this step.",
    )
    parser.add_argument(
        "--sun_k",
        type=int,
        default=2048,
        help="Number of UN structures to relax for SUN/MSUN metrics (0 disables).",
    )
    parser.add_argument(
        "--csp_match_workers", type=int, default=1,
        help="CPU processes for CSP top-1 structure matching during training (1 runs locally).",
    )
    parser.add_argument(
        "--csp_precise_topk_list",
        type=int,
        nargs="+",
        default=[],
        help="In CSP mode, evaluate precise runs with best-of-k metrics for each k in this list (e.g. --csp_precise_topk_list 1 20).",
    )
    parser.add_argument(
        "--csp_precise_topk_samples",
        type=int,
        default=0,
        help="In CSP precise mode, evaluate top-k over exactly this many targets (0 disables top-k eval).",
    )
    parser.add_argument(
        "--atom_count_strategy",
        type=str,
        default="empirical",
        choices=["fixed", "empirical"],
    )
    # EMA / ckpt
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--ckpt_every", type=int, default=0)
    parser.add_argument(
        "--extra_ckpt_steps", nargs="+", type=int, default=(),
        help="Keep numbered checkpoints at these steps in addition to periodic saves.",
    )
    parser.add_argument(
        "--initial_codebook", type=str, default=None,
        help="FP32 element table for a fresh training run. Resume and warm start use the checkpoint table.",
    )
    parser.add_argument(
        "--async_ckpt",
        action="store_true",
        help="Buffer one serialized checkpoint in host memory and write it in the background.",
    )
    parser.add_argument(
        "--ckpt_latest_only",
        action="store_true",
        help="When set, ckpt_every overwrites checkpoints/step_latest.pt instead of writing step_*.pt snapshots.",
    )
    parser.add_argument(
        "--best_ckpt",
        action="store_true",
        help="Track and save the best checkpoint based on sampling metrics (MSUN for DNG, MR/RMSE for CSP).",
    )
    parser.add_argument(
        "--best_ckpt_selector",
        type=str,
        default="auto",
        choices=BEST_CKPT_SELECTOR_CHOICES,
        help=(
            "Primary metric/tag preference for --best_ckpt. "
            "auto: DNG prefers precise MSUN, CSP uses val MR/RMSE ratio "
            "with sample-first tag order. "
            "legacy restores previous DNG sample-first ordering."
        ),
    )
    # Loss weights
    parser.add_argument(
        "--loss_weights",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 1.0),
        metavar=("A", "F", "Y"),
        help="Loss weights for type/coord/lattice.",
    )
    parser.add_argument(
        "--coord_loss_mode",
        type=str,
        default="cart_metric_vnorm_com",
        choices=["frac_mse", "cart_metric_vnorm_com"],
        help=(
            "Coordinate loss mode. "
            "'frac_mse' is legacy wrapped fractional MSE; "
            "'cart_metric_vnorm_com' uses Cartesian metric error, removes COM drift, "
            "and normalizes by ((V/N)^(1/3))^2."
        ),
    )
    # NOTE: legacy --lat_loss_mode flag removed. RF lattice loss is always
    # computed in (lengths/N^(1/3), angles_rad) "loss_features" space — the
    # only supported mode after the y1_mse legacy branch was deleted. See
    # src/fieldforge/core/modules/flow.py:compute_flow_loss for the implementation.

    parser.add_argument(
        "--rf_num_steps",
        type=int,
        default=50,
        help="Number of Euler steps for RF sampling (default: 50).",
    )
    parser.add_argument(
        "--rf_time_map",
        type=str,
        default="identity",
        choices=["identity", "logit"],
        help=(
            "Time reparameterization fed to TimeEmbedder in rflow mode. "
            "'identity' keeps t as-is (original RF convention); "
            "'logit' maps t -> log(t/(1-t)), matching EDM's log-SNR dynamic range."
        ),
    )
    parser.add_argument(
        "--rf_whiten",
        type=str,
        default="none",
        choices=["none", "lat", "lat_type"],
        help=(
            "Whiten selected RF state channels in the flow coordinate system. "
            "'lat_type' whitens lattice latent and atom type features. "
            "Whitening fractional coords ('lat_frac') is not supported — frac "
            "lives on the periodic torus and must remain in original space."
        ),
    )
    parser.add_argument(
        "--rf_whiten_stats_samples",
        type=int,
        default=0,
        help=(
            "Number of training structures used to compute RF whitening stats. "
            "0 uses the full training split."
        ),
    )
    parser.add_argument(
        "--rf_frac_path",
        type=str,
        default="iso",
        choices=["euclidean", "iso", "lattice"],
        help=(
            "Unified flow path for centered fractional coordinates. Replaces "
            "the legacy (--rf_frac_flow, --rf_frac_metric) pair. "
            "'euclidean' = no periodicity (R^3, randn noise, vanilla v=clean-noise; "
            "reserved for future non-crystal use). "
            "'iso' (default) = torus, rand-0.5 noise, componentwise wrap. "
            "'lattice' = torus, rand-0.5 noise, 27-image Cartesian-shortest "
            "wrap under G = L_clean L_clean^T (matches cart_metric_vnorm_com "
            "loss / GEM pairwise geometry)."
        ),
    )
    parser.add_argument(
        "--cs_conditioning",
        type=str,
        default="off",
        choices=["off", "crystal_system"],
        help=(
            "Symmetry conditioning signal. 'crystal_system' conditions the model "
            "on the 7 crystal systems (derived from each structure's space "
            "group) via an embedding added to the AdaLN conditioning vector; "
            "'off' (default) disables it (exact zero regression)."
        ),
    )
    parser.add_argument(
        "--rf_zero_centroid_velocity",
        action="store_true",
        help=(
            "Apply translation-gauge correction to fractional flow: training "
            "subtracts the valid-atom centroid of v_target_frac (after min-image "
            "wrap); sampler subtracts the centroid of predicted v_frac at every "
            "Euler step. Removes the random base-vs-data centroid offset (a "
            "non-physical translation degree of freedom) from the GT velocity, "
            "so the model isn't asked to recover it."
        ),
    )
    parser.add_argument(
        "--skip_nonfinite_step",
        type=str,
        default="true",
        choices=["true", "false"],
        help=(
            "If 'true', skip optimizer.step() / scheduler.step() / EMA update "
            "when loss or grad norm is non-finite (zeroes grads instead). "
            "Prevents NaN injection into AdamW state."
        ),
    )
    parser.add_argument(
        "--rf_t_dist",
        type=str,
        default="uniform",
        choices=["uniform", "logit_normal"],
        help=(
            "RF flow time t sampling distribution. 'uniform' is t~U(0,1). "
            "'logit_normal' samples y~N(mu,sigma) then t=sigmoid(y) (Flux/SD3 "
            "style); concentrates mass in middle of [0,1] and suppresses edges."
        ),
    )
    parser.add_argument(
        "--rf_t_mu",
        type=float,
        default=0.0,
        help="Mean of N(mu, sigma) when --rf_t_dist=logit_normal.",
    )
    parser.add_argument(
        "--rf_t_sigma",
        type=float,
        default=1.0,
        help="Std of N(mu, sigma) when --rf_t_dist=logit_normal.",
    )
    parser.add_argument(
        "--rf_train_noise_type",
        type=float,
        default=0.0,
        help=(
            "Stochastic interpolant eta for type channel in RF integration "
            "coordinates. Actual train noise is eta * 4t(1-t) * sqrt(1/N). "
            "0 disables."
        ),
    )
    parser.add_argument(
        "--rf_train_noise_frac",
        type=float,
        default=0.0,
        help=(
            "Stochastic interpolant eta for frac channel in RF integration "
            "coordinates. Actual train noise is eta * 4t(1-t) * sqrt(1/N). "
            "0 disables."
        ),
    )
    parser.add_argument(
        "--rf_train_noise_lat",
        type=float,
        default=0.0,
        help=(
            "Stochastic interpolant eta for lat channel in RF integration "
            "coordinates. Actual train noise is eta * 4t(1-t) * sqrt(1/N). "
            "0 disables."
        ),
    )
    parser.add_argument(
        "--rf_sb_velocity",
        action="store_true",
        help=(
            "Schrödinger-bridge self-consistency: when --rf_train_noise_* > 0, "
            "add the sigma'/sigma*(x-mu) correction term to the type/lat "
            "velocity target so the injected 4t(1-t) noise becomes a "
            "self-consistent stochastic interpolant instead of a biased "
            "regularizer. Applies to type + lat only (frac stays on its torus "
            "path). Off (default) = exact zero regression."
        ),
    )
    parser.add_argument(
        "--adamw_beta1",
        type=float,
        default=0.9,
        help="AdamW beta1 (first moment decay).",
    )
    parser.add_argument(
        "--adamw_beta2",
        type=float,
        default=0.999,
        help=(
            "AdamW beta2 (second moment decay). Lower (e.g. 0.95) shortens "
            "v_t memory; helps when late-training gradient amplitude shrinks "
            "and v_t becomes too small relative to occasional spikes."
        ),
    )
    parser.add_argument(
        "--stat_samples",
        type=int,
        default=1024,
        help="Number of dataset items to sample for input stats (0 to disable).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bfloat16 autocast for forward passes (CUDA only).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help=(
            "Wrap the model in torch.compile. Shapes are static here "
            "(drop_last + MiAd-padded seq len), so this is launch-overhead "
            "friendly. First step pays a one-time compile cost."
        ),
    )
    parser.add_argument(
        "--compile_blocks",
        action="store_true",
        help="Compile repeated Transformer blocks for training only. Exclusive with --compile.",
    )
    parser.add_argument(
        "--compile_mode",
        type=str,
        default="default",
        choices=["default", "reduce-overhead", "max-autotune"],
        help=(
            "torch.compile mode (only used when --compile is set). 'default' "
            "is the safe choice (kernel fusion) and works under DDP. "
            "'reduce-overhead' adds CUDA graphs (more launch-overhead savings) "
            "but is best validated on single-GPU runs."
        ),
    )
    parser.add_argument(
        "--share_train_edge_features",
        action="store_true",
        help="Share fixed per-layer GEM features during training. Can alter compiled rounding.",
    )
    parser.add_argument(
        "--ddp_bf16_compress",
        action="store_true",
        help="Reduce DDP gradient buckets in BF16. Changes rounding. Requires BF16-capable NCCL.",
    )
    parser.add_argument(
        "--fused_adamw",
        action="store_true",
        help=(
            "Use the fused CUDA AdamW kernel (one kernel for the whole update "
            "instead of many foreach ops). Same algorithm, faster, but fp32 "
            "rounding differs from the default foreach impl (~1e-6 rel drift), "
            "so it is NOT bit-identical — keep it consistent across compared "
            "ablation variants. Opt-in so existing scripts are unchanged."
        ),
    )
    parser.add_argument(
        "--csp",
        action="store_true",
        help="Enable Crystal Structure Prediction mode (fix atom types, zero type loss).",
    )
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    # Local import, same reason as in build_parser.
    from fieldforge.core.datasets import DATASET_NMAX_DEFAULTS
    from fieldforge.core.datasets.mp20_tokens import NMAX as DEFAULT_NMAX

    """Normalise aliases, resolve derived fields, and call parser.error for invalid combos."""
    if args.compile and args.compile_blocks:
        parser.error("--compile and --compile_blocks are mutually exclusive.")
    if args.type_encoding == "subatomic_tokenizer_pca":
        args.type_encoding = "subatomic_tokenizer_pca_24"
    args.nequip_relax_mode = str(args.nequip_relax_mode).strip().lower()
    try:
        args.csp_precise_topk_list = _normalize_topk_list(args.csp_precise_topk_list)
    except ValueError as exc:
        parser.error(str(exc))
    # --init_from (weights-only warm start) and --resume (full resume) are mutually
    # exclusive. In the CLI's auto-resume tri-state, 'auto' / 'none' are unresolved
    # literals and do not count as a real resume; only a resolved path does (_cli.py
    # actively clears init_from when a resume hit is found).
    if args.init_from and args.resume and str(args.resume).strip().lower() not in ("auto", "none"):
        parser.error(
            "--resume and --init_from are mutually exclusive: resume restores optimizer/"
            "scheduler/step, init_from only loads weights and starts from step 0."
        )
    if any(step <= 0 or step > args.max_steps for step in args.extra_ckpt_steps):
        parser.error("--extra_ckpt_steps must be within 1..max_steps.")
    if args.csp and args.best_ckpt_selector.startswith("dng_"):
        parser.error(
            f"--best_ckpt_selector={args.best_ckpt_selector} is DNG-only; "
            "use a CSP selector (auto/csp_*) when --csp is enabled."
        )
    if (not args.csp) and args.best_ckpt_selector.startswith("csp_"):
        parser.error(
            f"--best_ckpt_selector={args.best_ckpt_selector} is CSP-only; "
            "use a DNG selector (auto/legacy/dng_*) when --csp is disabled."
        )
    if args.csp_match_workers < 1:
        parser.error("--csp_match_workers must be >= 1.")
    if args.csp_precise_topk_samples < 0:
        parser.error("--csp_precise_topk_samples must be >= 0.")
    if args.coord_pos_mode == "rope" and (args.d_model // args.n_heads) % 2 != 0:
        parser.error(
            f"--coord_pos_mode rope needs an even head_dim, got "
            f"{args.d_model // args.n_heads} (d_model={args.d_model}, n_heads={args.n_heads})."
        )
    if args.use_mirage_infusion:
        if args.csp:
            parser.error(
                "--use_mirage_infusion is incompatible with --csp (mirage atoms "
                "are not meaningful for CSP, which fixes atom types from the target)."
            )
        _miad_supported_encodings = {
            "subatomic_tokenizer_pca_16",
            "subatomic_tokenizer_raw",
            "atomic_number",
        }
        if args.type_encoding not in _miad_supported_encodings:
            parser.error(
                f"--use_mirage_infusion supports {sorted(_miad_supported_encodings)} "
                f"(decode_logits_with_mirage is defined on each); got "
                f"{args.type_encoding}."
            )
        # Type whitening statistics are computed from real-atom PCA vectors
        # only (src/fieldforge/core/datasets/statistics.py:sample_input_stats).
        # The mirage class
        # prototype sits outside that distribution, so applying type whitening
        # blows its post-whitening norm to ~4-8x the real-atom scale and
        # creates an OOD velocity target — observed on the first run of this recipe as
        # grad_norm=NaN skips by step ~100. With type whitening off, real-atom
        # PCA vectors are already L2-normalized to unit norm anyway, so the
        # type channel loses nothing meaningful.
        if args.rf_whiten == "lat_type":
            parser.error(
                "--use_mirage_infusion is incompatible with --rf_whiten lat_type "
                "(type whitening uses real-atom-only stats and creates an OOD "
                "target for the mirage class). Use --rf_whiten lat (or none)."
            )
    if args.seed < 0:
        parser.error("--seed must be >= 0.")
    if args.rf_whiten_stats_samples < 0:
        parser.error("--rf_whiten_stats_samples must be >= 0.")
    if args.thermo_stability_check and args.nequip_relax_mode != "sequential":
        if str(args.thermo_mlip).strip().lower() != "nequip":
            parser.error("--nequip_relax_mode=batch requires --thermo_mlip nequip.")
        if args.nequip_relax_mode == "batch":
            if str(args.nequip_optimizer).strip() != "FIRE":
                parser.error(
                    "Batched NequIP currently supports only --nequip_optimizer FIRE."
                )
            if str(args.nequip_cell_filter).strip().lower() not in {"none", "frechet"}:
                parser.error(
                    "Batched NequIP currently supports only "
                    "--nequip_cell_filter none|frechet."
                )
    if args.d_model % args.n_heads != 0:
        parser.error("--d_model must be divisible by --n_heads.")
    if args.edge_bias_n_freqs <= 0:
        parser.error("--edge_bias_n_freqs must be > 0.")
    if args.edge_bias_hidden_dim <= 0:
        parser.error("--edge_bias_hidden_dim must be > 0.")
    if args.edge_bias_n_rbf <= 0:
        parser.error("--edge_bias_n_rbf must be > 0.")
    if args.edge_bias_rbf_max <= 0.0:
        parser.error("--edge_bias_rbf_max must be > 0.")
    if args.dataset_name == "custom" and args.nmax is None:
        parser.error("--nmax is required when --dataset_name custom.")

    dataset_default_nmax = DATASET_NMAX_DEFAULTS.get(args.dataset_name, DEFAULT_NMAX)
    nmax = int(args.nmax) if args.nmax is not None else int(dataset_default_nmax)
    if nmax <= 0:
        parser.error("--nmax must be a positive integer.")
    # Store resolved value so wandb config captures the effective setting.
    args.nmax = nmax


_BASE_KEY = "_base_"


class _SafeLoaderWithSciNotation(yaml.SafeLoader):
    """`yaml.SafeLoader` with a patch for a known PyYAML defect: the regex of the default
    float implicit resolver requires the mantissa to contain a decimal point, so
    scientific notation without a point such as `1e-5` is parsed as a string rather than
    a float (`2.0e-4` has a point and is unaffected). This pitfall is a common landmine
    for the learning-rate notation in training configs (`lr: 1e-4`), hence the local
    patch here, leaving the global `yaml.SafeLoader` untouched.
    """


_SafeLoaderWithSciNotation.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                |\.[0-9][0-9_]*(?:[eE][-+]?[0-9]+)?
                |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
                |[-+]?\.(?:inf|Inf|INF)
                |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def _yaml_safe_load(text: str) -> Any:
    """`yaml.safe_load`, but using `_SafeLoaderWithSciNotation` to correctly recognize
    scientific notation without a decimal point (see the class note above)."""
    return yaml.load(text, Loader=_SafeLoaderWithSciNotation)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; scalars and lists are replaced wholesale.

    Replacing lists wholesale is deliberate -- element-wise merging of positional
    parameters such as loss_weights: [type, frac, lat] would produce meaningless results.
    """
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def load_config(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict:
    """Load a yaml file and expand _base_ recursively."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"_base_ cycle detected at {path}")
    raw = _yaml_safe_load(path.read_text()) or {}
    base_ref = raw.pop(_BASE_KEY, None)
    if base_ref is None:
        return raw
    base_path = (path.parent / base_ref).resolve()
    base = load_config(base_path, _seen | {path})
    return _deep_merge(base, raw)


def _flatten(cfg: dict) -> dict[str, Any]:
    """Nested dict -> flat {flag_name: value}. Group names are organizational only and are
    not part of the flag name.

    Hence **a same-named key across groups is an error**, not "the later one overrides the
    earlier one" -- which one wins under that behavior depends on the order in which the
    keys appear in the YAML, a silent failure. Any name collision raises.
    """
    out: dict[str, Any] = {}
    seen_from: dict[str, str] = {}  # key -> which group it came from, for the error message

    def _walk(node: dict, group: str) -> None:
        for key, val in node.items():
            if isinstance(val, dict):
                _walk(val, key)
            else:
                if key in out:
                    raise ValueError(
                        f"config key {key!r} appears in two places "
                        f"({seen_from[key] or '<top level>'} and {group or '<top level>'}); "
                        f"group names are not part of the flag name, so same-named keys "
                        f"across groups would overwrite each other -- rename or merge them"
                    )
                out[key] = val
                seen_from[key] = group

    _walk(cfg, "")
    return out


# Known CLI-layer metadata keys (Task 15 review M4; csp/seeds were added by final review I1).
#
# These keys are not flags that every argparse parser registers uniformly; they are read
# by _cli.py directly from the nested cfg before flattening/dispatch:
# launcher.nproc_per_node / launcher.master_port feed _maybe_exec_torchrun to derive the
# torchrun command; run_name feeds _maybe_exec_torchrun as the hash seed for master_port
# and also feeds derive_report_dir to derive the default report directory name (run_name
# is a slight exception -- eval_dng.py does register --run_name, see
# test_config_to_args_passes_parser_specific_keys; but for the parsers that do not
# register it -- training / eval_csp / sample -- it is likewise CLI-layer information read
# straight from cfg by _cli.py, not a typo). csp feeds the
# `is_csp = bool(_flatten(cfg).get("csp", False))` in main() that decides whether to pick
# the eval_dng or the eval_csp parser (the same kind of exception as run_name -- csp is
# indeed a real flag ``--csp`` registered by the training parser, see `--csp` in
# build_parser; but none of the three eval_dng/eval_csp/sample parsers registers it, so
# for those three it is purely routing metadata read directly by _cli.py). seeds feeds
# _run_eval_seeds for N-seed slicing (configs/eval/lematbench.yaml) and is not a flag of
# any parser.
#
# config_to_args warns on every "key this parser does not recognize" in order to catch
# real typos (e.g. laerning_rate, which is not in --help). But for these few known CLI
# metadata keys the warning is just noise -- every configs/train/*.yaml has a launcher:
# section and the training parser never registered --nproc_per_node/--master_port, so
# every `fieldforge train` would print an "unrecognized key" warning;
# configs/eval/csp_*.yaml has csp: true and configs/eval/lematbench.yaml has seeds: [...],
# and before csp/seeds were added to this whitelist,
# `fieldforge eval -c configs/eval/csp_mp20.yaml` and
# `fieldforge eval -c configs/eval/lematbench.yaml` -- the two most mainstream evaluation
# paths -- printed an "unrecognized key" warning every time against a perfectly correct
# config (observed as `skipped: ['csp']` / `skipped: ['seeds']`). With too many warnings,
# the real typos that should be caught drown in them. Only these few **explicit** CLI
# metadata keys are exempted here, whitelist-style; do not turn this into a loose
# "ignore every unknown key" match that would swallow real typos as well.
_CLI_METADATA_KEYS = frozenset({"nproc_per_node", "master_port", "run_name", "csp", "seeds"})


def config_to_args(cfg: dict, parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Flatten the config into CLI argv and hand it to the **caller-supplied** parser.

    Going through the parser rather than constructing a Namespace directly reuses the
    existing type conversion, choices validation and defaults. Note that the parser is
    passed in by the caller -- the repository has 4 independent parsers (see Global
    Constraint 11), one each for training and the three evaluation entrypoints, and the
    same key (e.g. run_name) is a real flag on some parsers and not on others. So "which
    keys are not flags" cannot be hard-coded -- instead, ask the parser: only emit the
    option strings it actually registered, skip the rest (purely misspelled fields) with a
    warning; the known CLI-internal metadata blocks (see ``_CLI_METADATA_KEYS``, e.g. the
    launcher section) are skipped likewise but not counted in the warning.

    Membership is decided by option_strings rather than dest: this repository has
    store_true/store_false inverse switch pairs of the "one dest, two different flag
    names" kind, such as --use_noise_gate / --no_noise_gate (both with dest
    use_noise_gate). Filtering by the set of dests would misjudge --no_noise_gate as
    "unknown to the parser" and drop it, silently reproducing the very class of bug this
    function is meant to eliminate.
    """
    valid_flags = {opt for action in parser._actions for opt in action.option_strings}
    flat = _flatten(cfg)
    argv: list[str] = []
    skipped: list[str] = []
    for key, val in flat.items():
        flag = f"--{key}"
        if flag not in valid_flags:
            if key not in _CLI_METADATA_KEYS:
                skipped.append(key)
            continue
        if isinstance(val, bool):
            if val:
                argv.append(flag)
            elif f"--no-{key}" in valid_flags:
                # A BooleanOptionalAction (a switch defaulting to True, such as
                # compute_wasserstein) can only be turned off with an explicit --no-<key>;
                # emitting nothing falls back to the default True, and the false written
                # in the config would silently have no effect.
                argv.append(f"--no-{key}")
        elif isinstance(val, (list, tuple)):
            argv.append(flag)
            argv.extend(str(v) for v in val)
        else:
            argv.extend([flag, str(val)])
    if skipped:
        warnings.warn(
            f"config_to_args: config key(s) not recognized by this parser, "
            f"skipped: {sorted(skipped)}. Usually a typo, or the key is only valid for "
            f"another entrypoint -- check whether it is misspelled.",
            stacklevel=2,
        )
    return parser.parse_args(argv)


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """--set a.b=c; values are parsed as YAML to preserve their types.

    The input is deep-copied -- feeding the same base config repeatedly to different --set
    combinations for a sweep is the most natural use of this function, and with a shallow
    copy setdefault would get the shared nested dicts inside cfg, so this call's overrides
    would pollute the input in place and leak into the next call.
    """
    out = copy.deepcopy(cfg)
    for item in overrides:
        key_path, _, raw_val = item.partition("=")
        node = out
        parts = key_path.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _yaml_safe_load(raw_val)
    return out


def derive_report_dir(cfg: dict) -> str:
    """The protocol lives in the directory name, so the metric definition of a run is visible at a glance.

    Rule: ``outputs/eval_dng/<run_name>_aa<rf_aa_coords>_<thermo_count>`` (following the
    report directory naming of the historical evaluation scripts). CSP evaluation has no
    separate directory-naming precedent, so the same rule derives into ``outputs/eval_csp/``
    here, keeping the directory naming of the two evaluation paths consistent.
    """
    flat = _flatten(cfg)
    # When run_name is absent, fall back to a timestamp, **not** the literal "run".
    #
    # Why: CSP evaluation writes its results directly to <output_dir>/csp_eval_<split>.json
    # -- no run_name subdirectory and no timestamp fallback of its own (the DNG side,
    # eval_dng.py, has one). If this fell back to a fixed "run", evaluating two ckpts in a
    # row without an explicit --set output_dir= would make the second run **silently
    # overwrite** the first one's results. None of the four eval configs currently carries
    # a run_name, so this path is the default path, not a corner case.
    run_name = flat.get("run_name") or f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    workflow = "eval_csp" if flat.get("csp") else "eval_dng"
    aa = flat.get("rf_aa_coords", 0)
    thermo = flat.get("thermo_count", 0)
    return f"outputs/{workflow}/{run_name}_aa{aa}_{thermo}"
