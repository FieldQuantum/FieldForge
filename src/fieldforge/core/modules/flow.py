"""Rectified Flow training utilities for FieldForge.

Convention (mainstream, FlowMM / RF / SD3 / OT-CFM):
    t=0 = pure noise x_0,  t=1 = clean data x_1.
    x_t = (1-t)*x_0 + t*x_1 = (1-t)*noise + t*clean.
    Target velocity: v = x_1 - x_0 = clean - noise.
    Sampling: integrate from t=0 (noise init) to t=1 (data).
Training t sampling: Uniform(0, 1) by default.

NB: This is a deliberate flip from earlier versions of this codebase, which
used t=0=clean / t=1=noise. Those old checkpoints are NOT compatible with this
codebase — flow_time_to_gem_sigma direction and sampler integration direction
both reversed silently.
"""

import torch
from contextlib import nullcontext
from functools import lru_cache

from fieldforge.core.models.fieldforge.model import FieldForgeModel, mod1
from fieldforge.core.datasets.lattice_repr import lattice_latent_to_gram, y1_to_loss_features


def sample_t(
    bsz: int,
    device: torch.device,
    generator: torch.Generator | None = None,
    dist: str = "uniform",
    mu: float = 0.0,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Sample flow time t, shape (bsz,).

    dist:
      uniform:      t ~ U(0, 1).  logit(t) ~ Logistic(0, 1), std≈1.81.
      logit_normal: y ~ N(mu, sigma); t = sigmoid(y).  Mass concentrates near
                    sigmoid(mu); both edges of [0,1] are exponentially suppressed.
                    With (mu=0, sigma=1): P(t<0.05) = P(t>0.95) = **0.0016**
                    (uniform is 0.05 each side -> 31x suppression);
                    P(t>0.99) = 2.2e-6.  logit(t) ~ N(0,1), std=1.0.

                    🚨 Correction 2026-07-27: this used to say "≈0.026", which was **off by
                    16×**. The true value is 1-Phi(logit(0.95)) = 1-Phi(2.944) = 1.62e-3. That
                    wrong number long masked a real problem: flow_sampler's t grid is a
                    **uniform** linspace, with the final step at t=149/150=0.9933 (logit 5.0,
                    training mass 2.8e-7), and the anti-annealing used by CSP (aa=6) additionally
                    piles **15.7% of the total coordinate displacement** into t>0.90, a region
                    holding only 1.4% of the training mass (11x over-exposed; t>0.95 is 50x).
                    To add mass at the late end, tune **sigma** (1.6 -> P(t>0.95)=3.3%, and the
                    early end rises in step), not mu — mu=1.5 would cut P(t<0.05) to 4.4e-6.
    """
    d = dist.lower()
    if d == "uniform":
        return torch.rand(
            (bsz,), device=device, generator=generator, dtype=torch.float32
        )
    if d == "logit_normal":
        y = torch.randn(
            (bsz,), device=device, generator=generator, dtype=torch.float32
        )
        y = y * float(sigma) + float(mu)
        return torch.sigmoid(y)
    raise ValueError(f"Unsupported sample_t dist: {dist}")


def flow_interpolate(
    x0: torch.Tensor,
    x1: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    """Compute x_t = (1-t)*x_0 + t*x_1.  t is broadcast to x0 shape."""
    return (1.0 - t) * x0 + t * x1


def sb_velocity_correction(
    rf_train_noise: float,
    noise_step_std: float,
    t: torch.Tensor,
    eps: torch.Tensor,
) -> torch.Tensor:
    """Self-consistency (Schrödinger-bridge) velocity correction.

    When training-time noise n = A*eps is injected on top of the straight-line
    interpolation point mu_t (A = rf_train_noise * 4t(1-t) * noise_step_std, the
    current 4t(1-t) envelope), the consistent flow-matching target must add the
    Theorem-2.1 term sigma_t'/sigma_t * (x - mu_t) = sigma_t'/sigma_t * n. The
    t(1-t) factor cancels analytically, leaving the bounded closed form:

        v_corr = 4 * rf_train_noise * noise_step_std * (1 - 2t) * eps

    Use this closed form directly: sigma_t'/sigma_t * n is inf*0 at the
    endpoints. This form is finite everywhere (zero at t=0.5, and
    ±4*rf_train_noise*noise_step_std*eps at t=0 / t=1 — the Brownian-bridge
    strong pull-back).

    Args:
        rf_train_noise: per-channel training-noise amplitude (rf_train_noise_*).
        noise_step_std: sqrt(1 / rf_num_steps), the per-step noise scale.
        t: (B,) flow time.
        eps: the standard-normal noise drawn when this channel's training noise
            was injected; any shape whose leading dim is B.

    Returns:
        Correction tensor, same shape as eps.
    """
    t_b = t.reshape(t.shape[0], *([1] * (eps.ndim - 1))).to(
        device=eps.device, dtype=eps.dtype
    )
    coeff = 4.0 * float(rf_train_noise) * float(noise_step_std)
    return coeff * (1.0 - 2.0 * t_b) * eps


# 27-image offsets {-1,0,1}^3 for lattice-metric nearest-image search.
# Built once and broadcast at use sites; covers all min-image solutions for
# realistic (non-pathological) crystal cells, matching the convention in
# src/fieldforge/core/models/fieldforge/gem.py:_pairwise_min_image_geometry
# (pbc_radius=1).
_PBC_OFFSETS_27 = torch.tensor(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=torch.float32,
)


@lru_cache(maxsize=16)
def _pbc_offsets(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Avoid a synchronous CPU-to-device copy on every lattice interpolation.
    return _PBC_OFFSETS_27.to(device=device, dtype=dtype)


def wrap_frac_delta(
    delta: torch.Tensor,
    *,
    metric: str = "iso",
    lattice_latent: torch.Tensor | None = None,
    lattice_repr: str = "y1",
) -> torch.Tensor:
    """Wrap a centered fractional displacement to its nearest periodic image.

    metric:
        iso (default):
            Componentwise wrap (delta - round(delta)). Equivalent to
            minimizing the fractional L-infinity norm; agrees with
            Cartesian shortest only for orthogonal cells.
        lattice:
            Pick k in {-1, 0, 1}^3 minimizing
                (delta + k)^T G (delta + k),  G = L L^T,
            i.e. the true Cartesian-shortest periodic image. Consistent
            with cart_metric_vnorm_com loss and the GEM pairwise geometry
            (src/fieldforge/core/models/fieldforge/gem.py:_pairwise_min_image_geometry).
            Requires `lattice_latent`.
    """
    metric = str(metric).lower()
    if metric == "iso":
        return delta - torch.round(delta)
    if metric != "lattice":
        raise ValueError(f"Unsupported wrap_frac_delta metric: {metric!r}")
    if lattice_latent is None:
        raise ValueError("metric='lattice' requires lattice_latent")

    delta_pre = delta - torch.round(delta)  # center search around k=0
    offsets = _pbc_offsets(delta_pre.device, delta_pre.dtype)
    delta_images = delta_pre[:, :, None, :] + offsets[None, None, :, :]  # (B,N,27,3)

    gram = lattice_latent_to_gram(lattice_latent, lattice_repr=lattice_repr).to(
        dtype=delta_images.dtype
    )
    gram = torch.nan_to_num(gram, nan=0.0, posinf=0.0, neginf=0.0)

    dist2 = torch.einsum(
        "bnki,bij,bnkj->bnk", delta_images, gram, delta_images
    )
    dist2 = torch.nan_to_num(dist2, nan=0.0, posinf=0.0, neginf=0.0)

    min_idx = dist2.argmin(dim=-1, keepdim=True).unsqueeze(-1).expand(-1, -1, 1, 3)
    out = torch.gather(delta_images, dim=2, index=min_idx).squeeze(2)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def zero_mean_frac(
    delta: torch.Tensor,
    real_mask: torch.Tensor,
) -> torch.Tensor:
    """Subtract the valid-atom centroid from a fractional displacement field.

    Removes the per-sample translation gauge: a base/data pair differs by an
    arbitrary global tau, which leaks into v_target = base - data and forces
    the model to learn a trivially recoverable constant offset. Killing the
    centroid makes the GT velocity gauge-fixed.

    Note: deliberately does NOT re-apply min-image wrap after subtracting tau.
    Wrap is a per-atom torus operation; velocity is a collective field. Folding
    a single atom across ±0.5 after the centroid has been fixed would put the
    centroid back (see test case [+0.49, +0.49, +0.49, -0.49] -> tau=0.245 ->
    fold of -0.735 to +0.265 brings mean back to +0.25). The price is that
    |delta_i - tau| can briefly exceed 0.5; v_frac head bound is sized to 1.0
    to absorb this.

    Args:
        delta: (B, N, 3) fractional displacement, expected min-image-wrapped
            already by the caller (wrap_frac_delta(...) output).
        real_mask: (B, N) bool, True for valid atoms (i.e. ~pad_mask).
    """
    rm = real_mask[..., None].to(dtype=delta.dtype)
    n_valid = real_mask.sum(dim=1).clamp_min(1).to(dtype=delta.dtype)
    tau = (delta * rm).sum(dim=1) / n_valid[:, None]  # (B, 3)
    delta = delta - tau[:, None, :]
    delta = delta * rm
    return delta


def flow_torus_frac_interpolate(
    frac0: torch.Tensor,
    frac1: torch.Tensor,
    t: torch.Tensor,
    *,
    metric: str = "iso",
    lattice_latent: torch.Tensor | None = None,
    lattice_repr: str = "y1",
) -> torch.Tensor:
    """Interpolate centered fractional coordinates on the periodic torus.

    The inner delta wrap selects the metric (iso vs lattice). The outer wrap
    is always iso — it is just a fundamental-domain placement (positional
    convention), independent of metric choice.
    """
    delta = wrap_frac_delta(
        frac1 - frac0,
        metric=metric,
        lattice_latent=lattice_latent,
        lattice_repr=lattice_repr,
    )
    return wrap_frac_delta(frac0 + t * delta)


def legacy_frac_path(
    rf_frac_flow: str | None,
    rf_frac_metric: str | None,
) -> str:
    """Map deprecated (rf_frac_flow, rf_frac_metric) → unified rf_frac_path.

    Used by eval/sample loaders to read checkpoints saved before the rename.
    Returns the new path name in {euclidean, iso, lattice}.
    """
    flow = str(rf_frac_flow or "euclidean").lower()
    metric = str(rf_frac_metric or "iso").lower()
    if flow == "euclidean":
        return "euclidean"
    if flow == "torus":
        if metric not in ("iso", "lattice"):
            raise ValueError(f"Unknown legacy rf_frac_metric: {metric!r}")
        return metric
    raise ValueError(f"Unknown legacy rf_frac_flow: {flow!r}")


def apply_rf_time_map(t: torch.Tensor, mode: str, eps: float = 1e-3) -> torch.Tensor:
    """Map flow time t to a scalar range that better matches TimeEmbedder's design.

    TimeEmbedder uses sinusoidal positional embeddings with max_period=10000, which
    expects inputs with order-of-magnitude ~1 (EDM feeds c_noise ≈ 0.25·log σ,
    spanning roughly [-1.5, 1.1]). Raw t ∈ [0, 1] only exercises a narrow slice
    of the embedder's frequency bands. This helper re-maps t before the model
    sees it, without changing target velocity or the interpolation schedule.

    Modes:
        identity: t_in = t (baseline; kept for reproducibility).
        logit:    t_in = log(t' / (1 - t')), t' = t.clamp(eps, 1-eps).
                  t=0.5→0, t=0.1→~-2.2, t=0.9→~2.2, clamped to ≈[-6.9, 6.9].
    """
    if mode == "identity":
        return t
    if mode == "logit":
        t_c = t.clamp(min=eps, max=1.0 - eps)
        return torch.log(t_c / (1.0 - t_c))
    raise ValueError(f"Unsupported rf_time_map mode: {mode}")


def flow_time_to_gem_sigma(t: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Map RF flow time to a positive pseudo-sigma for GEM's noise gate.

    Mainstream convention: t=0 = pure noise, t=1 = clean. GEM expects an
    EDM-like sigma where small=clean and large=noisy, so (1-t)/t gives:
      t→0  (noise) → sigma→∞  → gate closes (don't trust geometry)
      t→1  (clean) → sigma→0  → gate opens   (use geometry)
    """
    t_c = t.to(dtype=torch.float32).clamp(min=eps, max=1.0 - eps)
    return (1.0 - t_c) / t_c


def _stats_value(
    stats: dict[str, torch.Tensor | list[float]] | None,
    key: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if stats is None or key not in stats:
        raise ValueError(f"RF whitening mode requires stats['{key}'].")
    value = stats[key]
    if not torch.is_tensor(value):
        value = torch.tensor(value, device=device, dtype=dtype)
    return value.to(device=device, dtype=dtype)


def _whiten_tensor(
    x: torch.Tensor,
    stats: dict[str, torch.Tensor | list[float]],
    name: str,
) -> torch.Tensor:
    mean = _stats_value(stats, f"{name}_mean", device=x.device, dtype=x.dtype)
    std = _stats_value(stats, f"{name}_std", device=x.device, dtype=x.dtype).clamp_min(1e-6)
    return (x - mean.view(*([1] * (x.dim() - 1)), -1)) / std.view(
        *([1] * (x.dim() - 1)), -1
    )


def _unwhiten_tensor(
    u: torch.Tensor,
    stats: dict[str, torch.Tensor | list[float]],
    name: str,
) -> torch.Tensor:
    mean = _stats_value(stats, f"{name}_mean", device=u.device, dtype=u.dtype)
    std = _stats_value(stats, f"{name}_std", device=u.device, dtype=u.dtype).clamp_min(1e-6)
    return u * std.view(*([1] * (u.dim() - 1)), -1) + mean.view(
        *([1] * (u.dim() - 1)), -1
    )


def _mode_has(mode: str, name: str) -> bool:
    """Check whether a whitening mode covers the named channel.

    Fractional coordinates are intentionally never whitened: they live on a
    [-0.5, 0.5] torus with a fixed periodic structure, and rescaling them by a
    per-axis std would break the wrap_frac_delta / torus interpolation
    invariants. So `name == "frac"` always returns False.
    """
    mode = str(mode).lower()
    if mode == "none":
        return False
    if mode == "lat":
        return name == "lat"
    if mode == "lat_type":
        return name in {"lat", "type"}
    raise ValueError(f"Unsupported rf_whiten mode: {mode}")


def apply_flow_whiten(
    values: dict[str, torch.Tensor],
    *,
    mode: str,
    stats: dict[str, torch.Tensor | list[float]] | None,
) -> dict[str, torch.Tensor]:
    """Whiten selected RF state channels before interpolation/integration."""
    out = dict(values)
    if _mode_has(mode, "type"):
        out["type"] = _whiten_tensor(values["type"], stats or {}, "type")
    if _mode_has(mode, "lat"):
        out["lat"] = _whiten_tensor(values["lat"], stats or {}, "lat")
    return out


def undo_flow_whiten(
    values: dict[str, torch.Tensor],
    *,
    mode: str,
    stats: dict[str, torch.Tensor | list[float]] | None,
) -> dict[str, torch.Tensor]:
    """Map selected RF state channels back to model/original space."""
    out = dict(values)
    if _mode_has(mode, "type"):
        out["type"] = _unwhiten_tensor(values["type"], stats or {}, "type")
    if _mode_has(mode, "lat"):
        out["lat"] = _unwhiten_tensor(values["lat"], stats or {}, "lat")
    return out


def _bound_velocities(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Soft-bound the raw head outputs into velocities (see flow_forward notes)."""
    return {
        "v_frac": 1.0 * torch.tanh(raw["coord_vel"] / 6.0),
        "v_lat": 10.0 * torch.tanh(raw["lattice_vel"] / 10.0),
        "v_type": 15.0 * torch.tanh(raw["type_logits"] / 15.0),
    }


def flow_forward(
    model: FieldForgeModel,
    type_t: torch.Tensor,
    frac_t: torch.Tensor,
    lat_t: torch.Tensor,
    pad_mask: torch.Tensor | None,
    t: torch.Tensor,
    autocast_dtype: torch.dtype | None = None,
    time_map: str = "identity",
    cs: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run model on the RF-noised inputs; return predicted velocities.

    Args:
        model: FieldForgeModel instance.
        type_t: (B, N, K) noised type features.
        frac_t: (B, N, 3) noised centered coords.
        lat_t: (B, 6) noised lattice latent.
        pad_mask: (B, N) bool, True = padding.
        t: (B,) flow time in [0, 1].
        autocast_dtype: optional autocast dtype.

    Returns:
        {"v_type", "v_frac", "v_lat", "raw"} where v_* are the raw head outputs.
    """
    type_t = type_t.to(dtype=torch.float32)
    frac_t = frac_t.to(dtype=torch.float32)
    lat_t = lat_t.to(dtype=torch.float32)
    t_sigma = apply_rf_time_map(t.to(dtype=torch.float32), time_map)

    frac_in = mod1(frac_t + 0.5)

    device_type = next(model.parameters()).device.type
    amp_ctx = (
        torch.autocast("cuda", dtype=autocast_dtype)
        if autocast_dtype is not None and device_type == "cuda"
        else nullcontext()
    )

    with amp_ctx:
        raw = model(
            type_t,
            frac_in,
            lat_t,
            pad_mask,
            t_sigma,  # noise-embedding scale needed for modulation
            lattice_bias_feats=lat_t,
            gem_sigma=flow_time_to_gem_sigma(t),  # pseudo-sigma scale for modulating the GEM noise gate
            cs=cs,
        )

    # Bound v_frac on the torus. v_target after min-image wrap is in [-0.5, 0.5];
    # after gauge-fix (zero_mean_frac, no second wrap) |v_target_i| can briefly
    # reach ~1.0 (delta_i ≈ -0.5, tau ≈ +0.5). Sized to 1.0 to cover both modes:
    # without gauge fix the model just learns to use [-0.5, 0.5]; with gauge fix
    # the head can reach the full physical range. tanh(raw / 6) saturates softly:
    # raw=±10 → v_frac≈±0.93, raw=±30 → ≈±0.999.
    # v_lat: lat is whitened to std≈1, K=10 near-identity in-range, caps BF16 spikes.
    # v_type: K=15 conservative so an unbounded-ckpt resume sees minimal drift.
    bounded = _bound_velocities(raw)

    return {
        "v_type": bounded["v_type"],
        "v_frac": bounded["v_frac"],
        "v_lat": bounded["v_lat"],
        "raw": raw,
    }


def compute_flow_loss(
    v_pred: dict[str, torch.Tensor],
    v_target: dict[str, torch.Tensor],
    clean_lat: torch.Tensor,
    pad_mask: torch.Tensor,
    loss_weights: dict[str, float],
    *,
    lat_t_white: torch.Tensor,
    t: torch.Tensor,
    lat_stats: dict,
    num_atoms: torch.Tensor,
    coord_loss_mode: str = "cart_metric_vnorm_com",
    lattice_repr: str = "y1",
    clean_frac: torch.Tensor | None = None,
    frac_t: torch.Tensor | None = None,
    mirage_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute RF velocity matching loss.

    Args:
        v_pred: {"type": (B,N,K), "frac": (B,N,3), "lat": (B,6)} predicted velocities.
        v_target: same structure, ground-truth velocities x_1 - x_0.
        clean_lat: (B, 6) clean lattice latent in **unwhitened y1 space**.
        pad_mask: (B, N) bool, True = padding.
        loss_weights: {"A": float, "F": float, "Y": float}.
        lat_t_white: (B, 6) noised lattice in whitened space at flow time `t`.
        t: (B,) flow time.
        lat_stats: dict with "lat_mean"/"lat_std" tensors.
        num_atoms: (B,) atom count per sample.
        coord_loss_mode: "frac_mse" or "cart_metric_vnorm_com".
        lattice_repr: "y1" (used for Gram matrix construction).
        clean_frac: (B,N,3) clean fractional coordinates. Currently unused in
            this loss (kept for backwards-compat with older sample paths).
        frac_t: (B,N,3) current RF fractional coordinates. Currently unused in
            this loss.

    Returns:
        {"loss_total", "loss_a", "loss_f", "loss_y"}.

    Lattice loss (always EDM-style "loss_features"): reconstruct clean lat via
    x_t + (1-t)*v_pred (RF identity in mainstream t=0=noise / t=1=clean
    convention), unwhiten back to y1, then decode through y1_to_loss_features
    so the MSE is measured in (lengths/N^(1/3), angles_rad) space — same
    geometric prior EDM uses for its lattice channel.
    """
    device = v_pred["type"].device
    # type_mask: all non-padding tokens contribute to type loss. With MiAd this
    # is all Nm tokens (pad_mask all False); without MiAd it's the original
    # real-atom set.
    type_mask = ~pad_mask
    # frac_mask: only real atoms contribute to frac / collision / volume losses.
    # In MiAd mode, mirage tokens have uniform-random GT frac, so including
    # them would corrupt both the velocity target and the collision penalty.
    if mirage_mask is not None:
        frac_mask = ~mirage_mask
    else:
        frac_mask = type_mask
    type_mask_exp = type_mask[..., None].float()
    frac_mask_exp = frac_mask[..., None].float()
    num_type_tokens = type_mask_exp.sum().clamp_min(1.0)
    num_frac_tokens = frac_mask_exp.sum().clamp_min(1.0)

    # Type loss: MSE over all non-padding tokens (includes mirage targets when MiAd is on).
    # Clamped counts already handle empty masks. Avoid reading CUDA scalars in Python.
    err_t = (v_pred["type"] - v_target["type"]) ** 2
    loss_t = (err_t * type_mask_exp).sum() / num_type_tokens
    diff = v_pred["frac"] - v_target["frac"]
    if coord_loss_mode == "frac_mse":
        err_f = diff ** 2
        loss_f = (err_f * frac_mask_exp).sum() / num_frac_tokens
    elif coord_loss_mode == "cart_metric_vnorm_com":
        atom_mask = frac_mask.float()
        atoms_per_sample = atom_mask.sum(dim=1).clamp_min(1.0)  # (B,)
        # Remove global translation drift (CoM)
        mean_diff = (diff * atom_mask[..., None]).sum(dim=1) / atoms_per_sample[:, None]
        diff_centered = diff - mean_diff[:, None, :]
        diff_centered = diff_centered * atom_mask[..., None]
        gram = lattice_latent_to_gram(clean_lat, lattice_repr=lattice_repr).to(
            dtype=diff_centered.dtype
        )
        gram = torch.nan_to_num(gram, nan=0.0, posinf=0.0, neginf=0.0)
        # |dr|^2 = df^T G df per atom
        dist2_cart = torch.einsum(
            "bni,bij,bnj->bn", diff_centered, gram, diff_centered
        )
        dist2_cart = torch.nan_to_num(
            dist2_cart, nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        # Normalize by ((V/N)^(1/3))^2
        vol = torch.sqrt(torch.linalg.det(gram).clamp_min(1e-12))
        scale = (vol / atoms_per_sample).clamp_min(1e-12).pow(1.0 / 3.0)
        dist2_norm = dist2_cart / (scale[:, None] ** 2)
        loss_f = (dist2_norm * atom_mask).sum() / atom_mask.sum().clamp_min(1.0)
    else:
        raise ValueError(f"Unsupported coord_loss_mode: {coord_loss_mode}")

    # Lattice loss: reconstruct clean lat from v_pred via x_t + (1-t)·v (RF
    # identity, mainstream t=0=noise / t=1=clean), unwhiten back to y1, then
    # decode through y1_to_loss_features so the MSE is measured in
    # (lengths/N^(1/3), angles_rad) space — same regularizing geometric prior
    # EDM uses for its lattice channel.
    v_pred_lat = v_pred["lat"]
    t_lat = t.view(-1, 1).to(device=v_pred_lat.device, dtype=v_pred_lat.dtype)
    clean_lat_white_pred = lat_t_white.to(
        device=v_pred_lat.device, dtype=v_pred_lat.dtype
    ) + (1.0 - t_lat) * v_pred_lat
    # When rf_whiten does not cover lattice (mode "none"), lat_t_white is already
    # in raw latent space and lat_stats carries no lat_mean/lat_std — the unwhiten
    # would be identity, so skip it (mirrors undo_flow_whiten's _mode_has gating).
    if lat_stats is not None and "lat_mean" in lat_stats:
        clean_lat_y1_pred = _unwhiten_tensor(clean_lat_white_pred, lat_stats, "lat")
    else:
        clean_lat_y1_pred = clean_lat_white_pred

    feat_pred = y1_to_loss_features(
        clean_lat_y1_pred,
        num_atoms.to(device=v_pred_lat.device),
    )
    feat_target = y1_to_loss_features(
        clean_lat.to(device=v_pred_lat.device, dtype=v_pred_lat.dtype),
        num_atoms.to(device=v_pred_lat.device),
    )
    err_y = (feat_pred - feat_target) ** 2
    loss_y = (
        err_y.mean() if err_y.numel() > 0 else torch.tensor(0.0, device=device)
    )

    total = (
        loss_weights["A"] * loss_t
        + loss_weights["F"] * loss_f
        + loss_weights["Y"] * loss_y
    )

    result = {
        "loss_total": total,
        "loss_a": loss_t,
        "loss_f": loss_f,
        "loss_y": loss_y,
    }

    return result
