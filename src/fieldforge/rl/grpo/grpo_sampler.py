"""GRPO / policy-gradient sampling for the Rectified-Flow generator (Phase 0).

The production `rf_sampler` integrates a deterministic ODE `x_{t+1}=x_t+dt·v(x,t)`
(or perturbs the *eval site* under `stochastic_eta_*`). Neither form gives a
tractable transition density `p(x_{t+1}|x_t)`, which policy gradient needs.

Here we add an **Euler–Maruyama SDE** form where each step is an explicit Gaussian
transition:

    v       = v_θ(x_t, t)                       # reuse flow_forward
    mean    = x_t + dt · v                       # RF drift (unchanged)
    x_{t+1} = mean + σ_t · ε ,  ε ~ N(0, I)      # added diffusion
    log p_θ(x_{t+1}|x_t,t) = Σ log N(x_{t+1}; mean, σ_t² I)

with per-channel `σ_t = eta_c · sched(t) · sqrt(dt)`. `sched(t)=4t(1-t)` matches the
training-time `rf_train_noise` shape (weak at the endpoints). The rollout is run
under no_grad to collect (x_t, x_{t+1}); the policy log-prob is *re-evaluated with
grad* by `recompute_trajectory_logprob` during the GRPO update (DDPO/FlowGRPO style).

torus note: frac lives on a torus; corrected runs map the Gaussian residual to
the nearest periodic image with `wrap_frac_delta`.  The trajectory stores an
explicit `frac_logprob_mode`, so behavior caching and policy recomputation can
never silently disagree.  `legacy_euclidean` is retained only for controlled
reproduction; `minimum_image` is the corrected default.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from fieldforge.core.modules.flow import (
    apply_flow_whiten,
    undo_flow_whiten,
    flow_forward,
    wrap_frac_delta,
    zero_mean_frac,
)

CHANNELS = ("type", "frac", "lat")
FRAC_LOGPROB_MODES = ("legacy_euclidean", "minimum_image")


def _validate_frac_logprob_mode(mode: str) -> str:
    mode = str(mode)
    if mode not in FRAC_LOGPROB_MODES:
        raise ValueError(
            f"unknown frac_logprob_mode={mode!r}; expected one of "
            f"{FRAC_LOGPROB_MODES}"
        )
    return mode


def noise_sigma(eta: float, t: float, dt: float, schedule: str = "mid") -> float:
    """Per-step Gaussian std for one channel.

    schedule="mid": eta · 4t(1-t) · sqrt(|dt|)  (matches rf_train_noise shape).
    schedule="const": eta · sqrt(|dt|).
    """
    base = eta * math.sqrt(abs(dt))
    if schedule == "const":
        return base
    if schedule == "mid":
        return base * (4.0 * t * (1.0 - t))
    raise ValueError(f"Unknown noise schedule: {schedule!r}")


def gaussian_transition_logprob(
    x_next: torch.Tensor,
    mean: torch.Tensor,
    sigma: float,
    valid_mask: torch.Tensor | None = None,
    *,
    periodic: bool = False,
) -> torch.Tensor:
    """log N(x_next; mean, sigma^2 I) per sample, summed over feature dims.

    Args:
        x_next, mean: (B, ..., D) — last dim is the feature dim.
        sigma: scalar std (> 0) for every dim of this channel/step.
        valid_mask: (B, N) bool (True = real atom) for atom-level channels
            (type/frac); None for cell-level channels (lat). Padding atoms
            contribute 0 to the log-prob.
        periodic: use the nearest periodic image of ``x_next - mean``.  This
            must be true for fractional coordinates after the sampled action
            has been wrapped back to the torus.

    Returns:
        (B,) per-sample log-probability for this channel at this step.
    """
    if sigma <= 0:
        raise ValueError("gaussian_transition_logprob requires sigma > 0.")
    var = sigma * sigma
    residual = x_next - mean
    if periodic:
        residual = wrap_frac_delta(residual)
    sq = residual ** 2  # (B, ..., D)
    logp_elem = -0.5 * (sq / var + math.log(2.0 * math.pi * var))
    logp = logp_elem.sum(dim=-1)  # collapse feature dim -> (B, ...)
    if valid_mask is not None:
        logp = logp * valid_mask.to(logp.dtype)
    while logp.dim() > 1:  # sum over atom dim(s) -> (B,)
        logp = logp.sum(dim=1)
    return logp


@dataclass
class GRPOTrajectory:
    """Recorded SDE rollout for one batch of samples (Phase-0 container)."""
    # per-step lists (len = num_steps); each entry is the whitened-space tensor
    states: dict[str, list[torch.Tensor]] = field(default_factory=lambda: {c: [] for c in CHANNELS})
    actions: dict[str, list[torch.Tensor]] = field(default_factory=lambda: {c: [] for c in CHANNELS})
    ts: list[float] = field(default_factory=list)
    dts: list[float] = field(default_factory=list)
    sigmas: dict[str, list[float]] = field(default_factory=lambda: {c: [] for c in CHANNELS})
    # per-step behavior-policy (= rollout-time policy) logp and active scalar count, per channel
    logp_old: dict = field(default_factory=lambda: {c: [] for c in CHANNELS})
    counts: dict = field(default_factory=lambda: {c: [] for c in CHANNELS})
    # Per step, per sample: fraction of active fractional-coordinate scalars
    # whose raw Euler–Maruyama action crossed a periodic boundary before wrap.
    frac_boundary_crossing: list[torch.Tensor] = field(default_factory=list)
    # Stored with the behavior trajectory so every recompute necessarily uses
    # the same transition-density semantics as the cached old log-prob.
    frac_logprob_mode: str = "minimum_image"
    # final clean sample in *model* (unwhitened) space
    final: dict[str, torch.Tensor] = field(default_factory=dict)
    pad_mask: torch.Tensor | None = None

    def num_steps(self) -> int:
        return len(self.ts)


def _drift_mean(model, state, t_b, pad_mask, real_mask, dt, *,
                whiten_mode, whiten_stats, autocast_dtype, time_map,
                zero_centroid_velocity, fixed_atom_types_rf):
    """mean = x_t + dt·v_θ(x_t,t), computed channel-wise in whitened space."""
    model_x = undo_flow_whiten(
        {"type": state["type"], "frac": state["frac"], "lat": state["lat"]},
        mode=whiten_mode, stats=whiten_stats,
    )
    pred = flow_forward(
        model=model, type_t=model_x["type"], frac_t=model_x["frac"],
        lat_t=model_x["lat"], pad_mask=pad_mask, t=t_b,
        autocast_dtype=autocast_dtype, time_map=time_map,
    )
    v_frac = pred["v_frac"]
    if zero_centroid_velocity:
        v_frac = zero_mean_frac(v_frac, real_mask)
    type_mean = state["type"] + dt * pred["v_type"]
    frac_mean = state["frac"] + dt * v_frac
    lat_mean = state["lat"] + dt * pred["v_lat"]
    if fixed_atom_types_rf is not None:
        type_mean = fixed_atom_types_rf.to(dtype=type_mean.dtype)
    return {"type": type_mean, "frac": frac_mean, "lat": lat_mean}


@torch.no_grad()
def sde_rollout(
    model,
    pad_mask: torch.Tensor,
    type_dim: int,
    *,
    num_steps: int = 50,
    eta_type: float = 0.5,
    eta_frac: float = 0.5,
    eta_lat: float = 0.5,
    noise_schedule: str = "mid",
    fixed_atom_types: torch.Tensor | None = None,
    autocast_dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
    time_map: str = "identity",
    whiten_mode: str = "none",
    whiten_stats: dict | None = None,
    frac_path: str = "lattice",
    zero_centroid_velocity: bool = False,
    frac_logprob_mode: str = "minimum_image",
) -> GRPOTrajectory:
    """Euler–Maruyama SDE rollout that records the trajectory for GRPO.

    Mirrors `rf_sampler` init/geometry but replaces the deterministic Euler step
    with an explicit Gaussian transition, storing (x_t, x_{t+1}, σ_t) per step.
    """
    device = pad_mask.device
    frac_logprob_mode = _validate_frac_logprob_mode(frac_logprob_mode)
    periodic_frac_logprob = frac_logprob_mode == "minimum_image"
    bsz, nmax = pad_mask.shape
    real_mask = ~pad_mask

    type_x = torch.randn((bsz, nmax, type_dim), device=device, generator=generator, dtype=torch.float32)
    if frac_path == "euclidean":
        frac_x = torch.randn((bsz, nmax, 3), device=device, generator=generator, dtype=torch.float32)
    else:
        frac_x = torch.rand((bsz, nmax, 3), device=device, generator=generator, dtype=torch.float32) - 0.5
    lat_x = torch.randn((bsz, 6), device=device, generator=generator, dtype=torch.float32)
    type_x = torch.where(real_mask[..., None], type_x, torch.zeros_like(type_x))
    frac_x = torch.where(real_mask[..., None], frac_x, torch.zeros_like(frac_x))

    fixed_atom_types_rf = fixed_atom_types
    if fixed_atom_types is not None:
        if whiten_mode != "none":
            fixed_atom_types_rf = apply_flow_whiten(
                {"type": fixed_atom_types.to(dtype=type_x.dtype), "frac": frac_x, "lat": lat_x},
                mode=whiten_mode, stats=whiten_stats,
            )["type"]
        type_x = fixed_atom_types_rf.to(dtype=type_x.dtype)

    t_steps = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)
    # Preserve the device's FP32 grid and differences, with one transfer per rollout.
    intervals = torch.stack((t_steps[:-1], t_steps.diff()), dim=1).tolist()
    etas = {"type": eta_type, "frac": eta_frac, "lat": eta_lat}
    traj = GRPOTrajectory(
        pad_mask=pad_mask.clone(), frac_logprob_mode=frac_logprob_mode
    )

    state = {"type": type_x, "frac": frac_x, "lat": lat_x}
    for i, (t_cur, dt) in enumerate(intervals):
        t_b = t_steps[i].expand(bsz)

        mean = _drift_mean(
            model, state, t_b, pad_mask, real_mask, dt,
            whiten_mode=whiten_mode, whiten_stats=whiten_stats,
            autocast_dtype=autocast_dtype, time_map=time_map,
            zero_centroid_velocity=zero_centroid_velocity,
            fixed_atom_types_rf=fixed_atom_types_rf,
        )

        next_state = {}
        for c in CHANNELS:
            sigma = noise_sigma(etas[c], t_cur, dt, noise_schedule)
            if sigma > 0.0 and not (c == "type" and fixed_atom_types is not None):
                eps = torch.randn(mean[c].shape, device=device, generator=generator, dtype=mean[c].dtype)
                x_next = mean[c] + sigma * eps
            else:
                sigma = 0.0
                x_next = mean[c]
            if c == "frac":
                x_unwrapped = x_next
                x_next = wrap_frac_delta(x_unwrapped)
                crossed = (x_unwrapped - x_next).abs() > 1e-6
                crossed = crossed & real_mask[..., None]
                denom = (real_mask.sum(1).clamp_min(1) * x_next.shape[-1]).to(
                    dtype=x_next.dtype
                )
                traj.frac_boundary_crossing.append(
                    crossed.to(x_next.dtype).sum(dim=(1, 2)).div(denom).detach()
                )
                x_next = torch.where(real_mask[..., None], x_next, torch.zeros_like(x_next))
            if c == "type":
                x_next = torch.where(real_mask[..., None], x_next, torch.zeros_like(x_next))
            # cache behavior logp (rollout-time policy) + active scalar count for rebuilding the PPO ratio
            if sigma > 0.0:
                vmask = None if c == "lat" else real_mask
                lp = gaussian_transition_logprob(
                    x_next, mean[c], sigma, valid_mask=vmask,
                    periodic=(c == "frac" and periodic_frac_logprob),
                )
                d = mean[c].shape[-1]
                cnt = (torch.full((bsz,), float(d), device=device)
                       if c == "lat" else real_mask.sum(1).float() * d)
            else:
                lp = torch.zeros(bsz, device=device)
                cnt = torch.zeros(bsz, device=device)
            traj.logp_old[c].append(lp.detach())
            traj.counts[c].append(cnt.detach())
            traj.states[c].append(state[c].detach().clone())
            traj.actions[c].append(x_next.detach().clone())
            traj.sigmas[c].append(sigma)
            next_state[c] = x_next
        traj.ts.append(t_cur)
        traj.dts.append(dt)
        state = next_state

    final = undo_flow_whiten(state, mode=whiten_mode, stats=whiten_stats)
    final["type"] = torch.where(real_mask[..., None], final["type"], torch.zeros_like(final["type"]))
    final["frac"] = torch.where(real_mask[..., None], final["frac"], torch.zeros_like(final["frac"]))
    traj.final = {k: v.detach() for k, v in final.items()}
    return traj


def transition_kl(
    policy,
    ref,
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
    return_by_channel: bool = False,
    policy_means: dict[int, dict[str, torch.Tensor]] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Analytic per-step Gaussian KL( policy(·|x_t) || ref(·|x_t) ), summed over steps.

    Both transitions are N(μ, σ²I) with the SAME σ, so KL = ‖μ_p - μ_r‖²/(2σ²).
    Numerically stable (no exp), unlike the k3 estimator on trajectory-level
    log-probs whose magnitude explodes. `normalize=True` divides by the active
    element count (per-dim mean) for O(1), interpretable magnitude. `step_subset`
    matches recompute_trajectory_logprob (same K-step subset → memory bound). Grad
    flows through μ_p (policy); μ_r (ref) is detached.
    """
    pad_mask = traj.pad_mask
    real_mask = ~pad_mask
    bsz = pad_mask.shape[0]
    real_atoms = real_mask.sum(dim=1).to(torch.float32)
    total = torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
    count = torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
    channel_total = {
        c: torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
        for c in CHANNELS
    }
    channel_count = {
        c: torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
        for c in CHANNELS
    }
    steps = range(traj.num_steps()) if step_subset is None else step_subset
    for i in steps:
        state = {c: traj.states[c][i] for c in CHANNELS}
        t_b = torch.full((bsz,), traj.ts[i], device=pad_mask.device, dtype=torch.float32)
        kw = dict(whiten_mode=whiten_mode, whiten_stats=whiten_stats,
                  autocast_dtype=autocast_dtype, time_map=time_map,
                  zero_centroid_velocity=zero_centroid_velocity,
                  fixed_atom_types_rf=fixed_atom_types_rf)
        if policy_means is None:
            mean_p = _drift_mean(policy, state, t_b, pad_mask, real_mask, traj.dts[i], **kw)
        else:
            # Only stochastic steps contributed to the per-step objective.
            if not _is_stochastic_step(traj, i):
                continue
            mean_p = policy_means[i]
        with torch.no_grad():
            mean_r = _drift_mean(ref, state, t_b, pad_mask, real_mask, traj.dts[i], **kw)
        for c in CHANNELS:
            sigma = traj.sigmas[c][i]
            if sigma <= 0.0:
                continue
            kl_c = ((mean_p[c] - mean_r[c]) ** 2).sum(dim=-1) / (2.0 * sigma * sigma)
            if c != "lat":
                kl_c = kl_c * real_mask.to(kl_c.dtype)
            while kl_c.dim() > 1:
                kl_c = kl_c.sum(dim=1)
            total = total + kl_c
            channel_total[c] = channel_total[c] + kl_c
            d = mean_p[c].shape[-1]
            active = (torch.full_like(real_atoms, float(d))
                      if c == "lat" else real_atoms * d)
            count = count + active
            channel_count[c] = channel_count[c] + active
    if normalize:
        total = total / count.clamp_min(1.0)
        channel_total = {
            c: channel_total[c] / channel_count[c].clamp_min(1.0)
            for c in CHANNELS
        }
    if return_by_channel:
        return total, channel_total
    return total


def recompute_trajectory_logprob(
    model,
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
) -> torch.Tensor:
    """Re-evaluate Σ_t log p_θ(action_t | state_t, t) **with grad** for GRPO.

    Returns (B,) trajectory log-prob. With `normalize=True` (default) the per-sample
    sum is divided by its active scalar-element count → a per-dim mean log-density,
    O(1) magnitude. `step_subset` restricts the (grad-carrying) recompute to a random
    subset of steps (DDPO-style) — the SDE rollout keeps all steps (no_grad, cheap),
    but backprop through all 50 steps × batch is too much memory; a K-step subset
    gives a stochastic gradient at ~K/T memory. Steps with σ=0 are skipped.
    """
    pad_mask = traj.pad_mask
    periodic_frac_logprob = (
        _validate_frac_logprob_mode(traj.frac_logprob_mode) == "minimum_image"
    )
    real_mask = ~pad_mask
    bsz = pad_mask.shape[0]
    real_atoms = real_mask.sum(dim=1).to(torch.float32)  # (B,)
    total = torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
    count = torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
    steps = range(traj.num_steps()) if step_subset is None else step_subset
    for i in steps:
        state = {c: traj.states[c][i] for c in CHANNELS}
        t_b = torch.full((bsz,), traj.ts[i], device=pad_mask.device, dtype=torch.float32)
        mean = _drift_mean(
            model, state, t_b, pad_mask, real_mask, traj.dts[i],
            whiten_mode=whiten_mode, whiten_stats=whiten_stats,
            autocast_dtype=autocast_dtype, time_map=time_map,
            zero_centroid_velocity=zero_centroid_velocity,
            fixed_atom_types_rf=fixed_atom_types_rf,
        )
        for c in CHANNELS:
            sigma = traj.sigmas[c][i]
            if sigma <= 0.0:
                continue
            vmask = None if c == "lat" else real_mask
            total = total + gaussian_transition_logprob(
                traj.actions[c][i], mean[c], sigma, valid_mask=vmask,
                periodic=(c == "frac" and periodic_frac_logprob),
            )
            d = mean[c].shape[-1]
            count = count + (d if c == "lat" else real_atoms * d)
    if normalize:
        total = total / count.clamp_min(1.0)
    return total


def subset_logp_from_cache(traj: GRPOTrajectory, step_subset, *, normalize: bool = True):
    """Rebuild the normalized subset logp from the per-step logp_old cached at rollout (no grad).

    Same protocol as recompute_trajectory_logprob(normalize=True): numerator = sum of
    logp_old over every channel within the subset, denominator = sum of the active scalar
    counts over the same subset."""
    bsz = traj.pad_mask.shape[0]
    device = traj.pad_mask.device
    total = torch.zeros(bsz, device=device)
    count = torch.zeros(bsz, device=device)
    for i in step_subset:
        for c in CHANNELS:
            total = total + traj.logp_old[c][i].to(device)
            count = count + traj.counts[c][i].to(device)
    if normalize:
        total = total / count.clamp_min(1.0)
    return total


def _is_stochastic_step(traj: GRPOTrajectory, i: int) -> bool:
    """Whether this step is stochastic (σ>0 in any channel). Endpoint steps with σ=0 (e.g.
    t=0) are deterministic and carry no policy-gradient signal; the per-step protocol skips
    them (otherwise zero-gradient terms would dilute the mean over steps)."""
    return any(traj.sigmas[c][i] > 0.0 for c in CHANNELS)


def recompute_per_step_logp_with_channels(
    model,
    traj: GRPOTrajectory,
    step_subset: list[int],
    *,
    whiten_mode: str = "none",
    whiten_stats: dict | None = None,
    autocast_dtype: torch.dtype | None = None,
    time_map: str = "identity",
    zero_centroid_velocity: bool = False,
    fixed_atom_types_rf: torch.Tensor | None = None,
    policy_means: dict[int, dict[str, torch.Tensor]] | None = None,
) -> tuple[list[torch.Tensor], dict[str, list[torch.Tensor]], dict[str, torch.Tensor]]:
    """Per-step joint and channel log-probs plus channel score-gradient RMS.

    The score diagnostic is the RMS norm per active scalar of
    ``d log p_c / d mean_c = residual_c / sigma_c**2``.  It is detached and
    therefore adds no graph retention while revealing which transition
    channel can dominate the policy gradient before model-Jacobian mixing.

    For every *stochastic* step i in step_subset, returns one (B,) tensor
    = Σ_c log p_θ(action[c][i]|state[c][i],t_i) (summed over the three channels within that
    step only). Deterministic steps (all σ≤0) are skipped → the returned list has
    length = number of stochastic steps in the subset, exactly aligned with
    `subset_per_step_logp_old`. The mean computation is verbatim identical to
    `recompute_trajectory_logprob`, so with policy=ref (the rollout policy) every step's
    logp == the cached logp_old (the premise for PPO ratio≡1).

    The essential difference from the trajectory-level protocol: the ratio
    exp(lp_new_i-lp_old_i) is taken at a **single step** (only ~D_i dims inside the
    exponent) → no explosion; the gradient ∂lp_i/∂μ = (x-μ)/σ² (no 1/count factor) → not
    strangled. This is the "healthy point" missing between the normalize true/false
    extremes.
    """
    pad_mask = traj.pad_mask
    periodic_frac_logprob = (
        _validate_frac_logprob_mode(traj.frac_logprob_mode) == "minimum_image"
    )
    real_mask = ~pad_mask
    bsz = pad_mask.shape[0]
    out: list[torch.Tensor] = []
    by_channel: dict[str, list[torch.Tensor]] = {c: [] for c in CHANNELS}
    score_sq = {
        c: torch.zeros((), device=pad_mask.device, dtype=torch.float32)
        for c in CHANNELS
    }
    score_count = {
        c: torch.zeros((), device=pad_mask.device, dtype=torch.float32)
        for c in CHANNELS
    }
    for i in step_subset:
        if not _is_stochastic_step(traj, i):
            continue
        state = {c: traj.states[c][i] for c in CHANNELS}
        t_b = torch.full((bsz,), traj.ts[i], device=pad_mask.device, dtype=torch.float32)
        mean = _drift_mean(
            model, state, t_b, pad_mask, real_mask, traj.dts[i],
            whiten_mode=whiten_mode, whiten_stats=whiten_stats,
            autocast_dtype=autocast_dtype, time_map=time_map,
            zero_centroid_velocity=zero_centroid_velocity,
            fixed_atom_types_rf=fixed_atom_types_rf,
        )
        if policy_means is not None:
            # Keep gradients for the KL term. The caller owns this map for one update.
            policy_means[i] = mean
        lp_i = torch.zeros(bsz, device=pad_mask.device, dtype=torch.float32)
        for c in CHANNELS:
            sigma = traj.sigmas[c][i]
            if sigma <= 0.0:
                by_channel[c].append(torch.zeros_like(lp_i))
                continue
            vmask = None if c == "lat" else real_mask
            lp_c = gaussian_transition_logprob(
                traj.actions[c][i], mean[c], sigma, valid_mask=vmask,
                periodic=(c == "frac" and periodic_frac_logprob),
            )
            by_channel[c].append(lp_c)
            lp_i = lp_i + lp_c
            with torch.no_grad():
                residual = traj.actions[c][i] - mean[c]
                if c == "frac" and periodic_frac_logprob:
                    residual = wrap_frac_delta(residual)
                score = residual / (sigma * sigma)
                if c != "lat":
                    score = score * real_mask[..., None].to(score.dtype)
                    active = real_mask.sum().to(score.dtype) * score.shape[-1]
                else:
                    active = torch.tensor(
                        score.numel(), device=score.device, dtype=score.dtype
                    )
                score_sq[c] = score_sq[c] + score.square().sum()
                score_count[c] = score_count[c] + active
        out.append(lp_i)
    score_rms = {
        c: torch.sqrt(score_sq[c] / score_count[c].clamp_min(1.0))
        for c in CHANNELS
    }
    return out, by_channel, score_rms


def recompute_per_step_logp(
    model,
    traj: GRPOTrajectory,
    step_subset: list[int],
    **kwargs,
) -> list[torch.Tensor]:
    """Backward-compatible joint per-step log-prob API."""
    joint, _, _ = recompute_per_step_logp_with_channels(
        model, traj, step_subset, **kwargs
    )
    return joint


def subset_per_step_logp_old(traj: GRPOTrajectory, step_subset) -> list[torch.Tensor]:
    """Cached per-step behavior logp (no grad), aligned with `recompute_per_step_logp` under
    the same protocol: for the same set of *stochastic* steps, entry = Σ_c traj.logp_old[c][i]."""
    device = traj.pad_mask.device
    out: list[torch.Tensor] = []
    for i in step_subset:
        if not _is_stochastic_step(traj, i):
            continue
        lp = torch.zeros(traj.pad_mask.shape[0], device=device)
        for c in CHANNELS:
            lp = lp + traj.logp_old[c][i].to(device)
        out.append(lp)
    return out


def subset_per_step_channel_logp_old(
    traj: GRPOTrajectory,
    step_subset: list[int],
) -> dict[str, list[torch.Tensor]]:
    """Cached behavior log-prob split by transition channel."""
    device = traj.pad_mask.device
    out: dict[str, list[torch.Tensor]] = {c: [] for c in CHANNELS}
    for i in step_subset:
        if not _is_stochastic_step(traj, i):
            continue
        for c in CHANNELS:
            out[c].append(traj.logp_old[c][i].to(device))
    return out
