import math

import torch

from fieldforge.core.modules.flow import (
    apply_flow_whiten,
    flow_forward,
    undo_flow_whiten,
    wrap_frac_delta,
    zero_mean_frac,
)
from fieldforge.core.models.fieldforge.model import FieldForgeModel


def clamp_lattice_latent(lat: torch.Tensor, lattice_repr: str) -> torch.Tensor:
    rep = lattice_repr.lower()
    if rep == "y1":
        # log lengths ~ exp in [0.006, 148], cosines safe for arccos.
        lat[..., :3] = lat[..., :3].clamp(min=-5.0, max=5.0)
        lat[..., 3:] = lat[..., 3:].clamp(min=-0.999, max=0.999)
        return lat
    raise ValueError(f"Unsupported lattice representation: {lattice_repr}")


@torch.no_grad()
def rf_aa_scale(t: float, aa: float, t0: float = 0.0, power: float = 1.0) -> float:
    """Anti-annealing drift multiplier for the RF Euler step.

    Ports the EDM `aa_rho` idea to Rectified Flow: amplify the velocity update
    as the trajectory approaches the data manifold. Parametric shape family:

        scale(t) = 1 + aa * max(0, (t - t0) / (1 - t0)) ** power

    The defaults (t0=0, power=1) reproduce the historical linear ramp
    scale(t) = 1 + aa * t bit-exactly. The paper checkpoint's EDM factor
    alpha_i = max(1, dsigma_aa/dsigma) stays pinned at 1 early and ramps only
    near the data end — t0 (delayed onset) and power (curvature) cover that
    shape. scale is 1 at the noise end, 1+aa at the data end (any shape), and
    exactly 1 everywhere when aa=0 (bit-exact zero regression).
    """
    if not 0.0 <= t0 < 1.0:
        raise ValueError(f"rf aa t0 must be in [0, 1), got {t0}")
    if power <= 0.0:
        raise ValueError(f"rf aa power must be > 0, got {power}")
    ramp = (float(t) - t0) / (1.0 - t0)
    if ramp <= 0.0:
        return 1.0
    if power != 1.0:
        ramp = ramp**power
    return 1.0 + aa * ramp


@torch.no_grad()
def rf_aa_karras_alphas(
    num_steps: int,
    rho_aa: float,
    rho: float = 7.0,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    max_scale: float = 0.0,
) -> list[float]:
    """Faithful port of the paper's anti-annealing factor (Eq.77-79).

    Two Karras schedules over the same step grid — the real one (rho) and an
    auxiliary one (rho_aa) — and the factor is the ratio of their per-step
    sigma decrements:

        alpha_i = max(1, (s_aa[i] - s_aa[i+1]) / (s[i] - s[i+1]))

    Unlike our `rf_aa_scale` linear ramp, this is a **hump**: ~1 at the noise
    end, peaking around progress ~0.87, then rolling back off over the final
    steps. That terminal roll-off is the part the linear family cannot express
    (it keeps amplifying all the way to t=1, where the sweep showed geometry
    degrades). rho_aa == rho collapses the ratio to 1 (anti-annealing off);
    smaller rho_aa amplifies more.

    `max_scale` > 0 applies the optional cap of Eq.79 (the paper ckpt ships
    aa_frac_max_scale=0.0, i.e. uncapped).
    """
    if rho_aa <= 0.0:
        raise ValueError(f"rf aa rho_aa must be > 0, got {rho_aa}")
    if rho <= 0.0:
        raise ValueError(f"rf aa rho must be > 0, got {rho}")

    def _karras(r: float) -> list[float]:
        lo, hi = sigma_min ** (1.0 / r), sigma_max ** (1.0 / r)
        n = max(num_steps, 2)
        return [(hi + i / (n - 1) * (lo - hi)) ** r for i in range(num_steps + 1)]

    sig = _karras(rho)
    sig_aa = _karras(rho_aa)

    alphas: list[float] = []
    for i in range(num_steps):
        d = sig[i] - sig[i + 1]
        d_aa = sig_aa[i] - sig_aa[i + 1]
        a = 1.0 if d <= 0.0 else max(1.0, d_aa / d)
        if max_scale > 0.0:
            a = min(a, max_scale)
        alphas.append(a)
    return alphas


def flow_sampler(
    model: FieldForgeModel,
    pad_mask: torch.Tensor,
    type_dim: int,
    num_steps: int = 50,
    fixed_atom_types: torch.Tensor | None = None,
    lattice_repr: str = "y1",
    autocast_dtype: torch.dtype | None = None,
    generator: torch.Generator | None = None,
    time_map: str = "identity",
    whiten_mode: str = "none",
    whiten_stats: dict[str, torch.Tensor | list[float]] | None = None,
    frac_path: str = "iso",
    stochastic_eta_type: float = 0.0,
    stochastic_eta_frac: float = 0.0,
    stochastic_eta_lat: float = 0.0,
    stochastic_t_min: float = 0.05,
    stochastic_t_max: float = 0.95,
    zero_centroid_velocity: bool = False,
    cs: torch.Tensor | None = None,
    aa_coords: float = 0.0,
    aa_lattice: float = 0.0,
    aa_t0: float = 0.0,
    aa_power: float = 1.0,
    aa_shape: str = "linear",
    aa_rho_coords: float = 7.0,
    aa_rho_lattice: float = 7.0,
    aa_max_scale: float = 0.0,
    solver: str = "euler",
    readout_t: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Rectified Flow Euler sampler.  Integrates dx/dt = v(x,t) from t=0 to t=1.

    Mainstream convention: t=0 = pure noise (init), t=1 = clean data (output).
    x_0 ~ randn / rand-0.5; v_target = clean - noise; dt > 0.

    Stochasticity (optional): per-channel `stochastic_eta_*` injects noise at
    each evaluation site with std proportional to 4·t·(1-t)·sqrt(|dt|), the
    same schedule used by the training-time `--rf_train_noise_*` (stochastic
    interpolant style: weak at endpoints, strongest mid-time). The legacy
    EDM-style S_churn/S_min/S_max/S_noise mechanism was removed.

    Args:
        model: FieldForgeModel instance.
        pad_mask: (B, N) bool, True = padding.
        type_dim: dimension of per-atom type features.
        num_steps: number of Euler steps (default 50).
        fixed_atom_types: if not None, (B, N, type_dim) fixed type features for CSP.
        lattice_repr: "y1".
        autocast_dtype: optional autocast dtype.
        generator: optional torch.Generator for reproducibility.
        readout_t: early-stop / clean-readout time. 1.0 (default) = integrate
            the whole grid exactly as before (**bit-identical** default path).
            When < 1.0, the integration stops at the first grid point with
            t >= readout_t and returns the model's own clean-structure estimate
            x̂1 = x_t + (1-t)·v̂ instead of continuing to step.

            Why this exists: on the near-clean tail the velocity head decomposes
            as v̂ = x̂1 − x̂0. The x̂1 part ("where is the clean structure") is
            accurate, but x̂0 ("which noise did I come from") is unidentifiable
            there — measured coord velocity MSE at t=0.9933 is 2.1x the
            predict-the-mean floor (Var(v_target)=0.0800), i.e. the head emits a
            confident but uncorrelated guess. Anti-annealing then multiplies that
            whole vector: at the last step scale·dt/(1−t) ≈ 7, so the update is
            x ← x + 7(x̂1 − x), buying "reach x̂1 faster" at the price of 7x the
            hallucinated x̂0 noise. Reading x̂1 out directly gets the numerator
            without the multiplier. The measured crossover (velocity MSE = floor)
            sits at t ≈ 0.93, so t* ∈ [0.90, 0.98] is the interesting range.

    Returns:
        {"type": (B,N,type_dim), "frac": (B,N,3), "lat": (B,6)}.
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported rf solver: {solver!r} (expected 'euler' or 'heun')")
    if aa_shape not in ("linear", "karras"):
        raise ValueError(
            f"Unsupported rf aa_shape: {aa_shape!r} (expected 'linear' or 'karras')"
        )

    # "karras" = faithful port of the paper's Eq.77-78 factor (a hump that rolls
    # off near t=1); "linear" = our 1 + aa*t ramp (optionally shaped by t0/power).
    aa_alphas_frac: list[float] | None = None
    aa_alphas_lat: list[float] | None = None
    if aa_shape == "karras":
        aa_alphas_frac = rf_aa_karras_alphas(
            num_steps, rho_aa=aa_rho_coords, max_scale=aa_max_scale
        )
        aa_alphas_lat = rf_aa_karras_alphas(
            num_steps, rho_aa=aa_rho_lattice, max_scale=aa_max_scale
        )

    device = pad_mask.device
    bsz, nmax = pad_mask.shape
    real_mask = ~pad_mask

    # Initialize x_1 ~ N(0, I) in the RF integration coordinate system.
    type_x = torch.randn(
        (bsz, nmax, type_dim), device=device, generator=generator, dtype=torch.float32
    )
    if frac_path == "euclidean":
        frac_x = torch.randn(
            (bsz, nmax, 3), device=device, generator=generator, dtype=torch.float32
        )
    elif frac_path in ("iso", "lattice"):
        frac_x = torch.rand(
            (bsz, nmax, 3), device=device, generator=generator, dtype=torch.float32
        ) - 0.5
    else:
        raise ValueError(f"Unsupported rf_frac_path: {frac_path!r}")
    lat_x = torch.randn((bsz, 6), device=device, generator=generator, dtype=torch.float32)

    type_x = torch.where(real_mask[..., None], type_x, torch.zeros_like(type_x))
    frac_x = torch.where(real_mask[..., None], frac_x, torch.zeros_like(frac_x))

    if fixed_atom_types is not None:
        type_x = fixed_atom_types.to(dtype=type_x.dtype)
    fixed_atom_types_rf = fixed_atom_types
    if fixed_atom_types is not None and whiten_mode != "none":
        fixed_atom_types_rf = apply_flow_whiten(
            {
                "type": fixed_atom_types.to(dtype=type_x.dtype),
                "frac": frac_x,
                "lat": lat_x,
            },
            mode=whiten_mode,
            stats=whiten_stats,
        )["type"]
        type_x = fixed_atom_types_rf.to(dtype=type_x.dtype)

    # Time grid: t=0 (noise) -> t=1 (clean). dt > 0; x_new = x + dt * v.
    t_steps = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)

    stochastic_enabled = (
        stochastic_eta_type > 0.0
        or stochastic_eta_frac > 0.0
        or stochastic_eta_lat > 0.0
    )

    for i in range(num_steps):
        t_cur = t_steps[i]
        t_next = t_steps[i + 1]
        dt = t_next - t_cur  # positive (t goes from 0 → 1)

        t_b = t_cur.expand(bsz)

        type_eval = type_x
        frac_eval = frac_x
        lat_eval = lat_x
        if stochastic_enabled and i < num_steps - 1:
            t_float = float(t_cur)
            if stochastic_t_min <= t_float <= stochastic_t_max:
                sched = 4.0 * t_float * (1.0 - t_float)
                step_std = sched * math.sqrt(abs(float(dt)))
                if step_std > 0.0:
                    if stochastic_eta_type > 0.0 and fixed_atom_types is None:
                        eps_type = torch.randn(
                            type_x.shape,
                            device=device,
                            generator=generator,
                            dtype=type_x.dtype,
                        )
                        type_eval = type_x + stochastic_eta_type * step_std * eps_type
                        type_eval = torch.where(
                            real_mask[..., None], type_eval, torch.zeros_like(type_eval)
                        )
                    if stochastic_eta_lat > 0.0:
                        eps_lat = torch.randn(
                            lat_x.shape,
                            device=device,
                            generator=generator,
                            dtype=lat_x.dtype,
                        )
                        lat_eval = lat_x + stochastic_eta_lat * step_std * eps_lat
                    if stochastic_eta_frac > 0.0:
                        eps_frac = torch.randn(
                            frac_x.shape,
                            device=device,
                            generator=generator,
                            dtype=frac_x.dtype,
                        )
                        frac_eval = frac_x + stochastic_eta_frac * step_std * eps_frac
                        if frac_path != "euclidean":
                            frac_eval = wrap_frac_delta(frac_eval)
                        frac_eval = torch.where(
                            real_mask[..., None], frac_eval, torch.zeros_like(frac_eval)
                        )

        def _velocities(type_s, frac_s, lat_s, t_vec):
            """Model velocities at an RF-space state; returns (pred, v_frac)."""
            mx = undo_flow_whiten(
                {"type": type_s, "frac": frac_s, "lat": lat_s},
                mode=whiten_mode,
                stats=whiten_stats,
            )

            p = flow_forward(
                model=model,
                type_t=mx["type"],
                frac_t=mx["frac"],
                lat_t=mx["lat"],
                pad_mask=pad_mask,
                t=t_vec,
                autocast_dtype=autocast_dtype,
                time_map=time_map,
                cs=cs,
            )

            vf = p["v_frac"]
            if zero_centroid_velocity:
                # Match the training-time gauge: GT velocity has zero valid-atom
                # centroid, so the model's prediction must be projected onto the
                # same gauge here. zero_mean_frac never wraps — wrap is a per-atom
                # torus op that breaks the collective zero-mean we want to keep.
                vf = zero_mean_frac(vf, real_mask)
            return p, vf

        pred, v_frac_step = _velocities(type_eval, frac_eval, lat_eval, t_b)

        # Early clean-readout (--rf_readout_t): stop integrating and emit the RF
        # identity x̂1 = x_t + (1-t)·v̂. No aa (the identity is exact, amplifying
        # it would be meaningless) and no Heun corrector (nothing left to correct).
        # The `i == num_steps - 1` arm matters: the last *interior* grid point is
        # (num_steps-1)/num_steps, so e.g. readout_t=0.999 with 150 steps would
        # otherwise never fire and silently integrate to the end. With it, any
        # readout_t < 1.0 is guaranteed to replace at least the final raw step.
        if readout_t < 1.0 and (float(t_cur) >= readout_t or i == num_steps - 1):
            om = float(1.0 - t_cur)
            type_x = type_eval + om * pred["v_type"]
            frac_x = wrap_frac_delta(frac_eval + om * v_frac_step)
            lat_x = lat_eval + om * pred["v_lat"]
            if fixed_atom_types is not None:
                type_x = fixed_atom_types_rf.to(dtype=type_x.dtype)
            break

        # Anti-annealing: amplify the frac / lattice drift toward the data end
        # (scale == 1 when aa==0, so the default path is bit-identical).
        if aa_alphas_frac is not None:
            scale_frac = aa_alphas_frac[i]
            scale_lat = aa_alphas_lat[i]
        else:
            scale_frac = rf_aa_scale(t_cur, aa_coords, t0=aa_t0, power=aa_power)
            scale_lat = rf_aa_scale(t_cur, aa_lattice, t0=aa_t0, power=aa_power)

        v_type_step = pred["v_type"]
        v_lat_step = pred["v_lat"]
        if solver == "heun" and i < num_steps - 1:
            # Predictor-corrector. The corrector is skipped on the final step:
            # it would evaluate at t=1.0, which apply_rf_time_map(logit) clamps
            # to 0.999 (logit≈6.9) — far into the tail the model never trained on.
            type_p = type_eval + dt * v_type_step
            frac_p = wrap_frac_delta(frac_eval + (scale_frac * dt) * v_frac_step)
            lat_p = lat_eval + (scale_lat * dt) * v_lat_step
            if fixed_atom_types is not None:
                type_p = fixed_atom_types_rf.to(dtype=type_p.dtype)
            pred2, v_frac2 = _velocities(type_p, frac_p, lat_p, t_steps[i + 1].expand(bsz))
            # aa scales the averaged derivative == scaling v1 and v2 by the same
            # per-step factor, matching EDM's aa_rho structure.
            v_type_step = 0.5 * (v_type_step + pred2["v_type"])
            v_frac_step = 0.5 * (v_frac_step + v_frac2)
            v_lat_step = 0.5 * (v_lat_step + pred2["v_lat"])

        type_x = type_eval + dt * v_type_step
        frac_x = frac_eval + (scale_frac * dt) * v_frac_step
        lat_x = lat_eval + (scale_lat * dt) * v_lat_step

        # Wrap centered coords in original coordinate space.
        frac_x = wrap_frac_delta(frac_x)

        if fixed_atom_types is not None:
            type_x = fixed_atom_types_rf.to(dtype=type_x.dtype)

    # Post-processing
    final_x = undo_flow_whiten(
        {"type": type_x, "frac": frac_x, "lat": lat_x},
        mode=whiten_mode,
        stats=whiten_stats,
    )
    type_x = final_x["type"]
    frac_x = final_x["frac"]
    lat_x = final_x["lat"]

    type_x = torch.where(real_mask[..., None], type_x, torch.zeros_like(type_x))
    frac_x = torch.where(real_mask[..., None], frac_x, torch.zeros_like(frac_x))

    lat_x = torch.nan_to_num(lat_x, nan=0.0, posinf=10.0, neginf=-10.0)
    type_x = torch.nan_to_num(type_x, nan=0.0, posinf=10.0, neginf=-10.0)
    frac_x = torch.nan_to_num(frac_x, nan=0.0, posinf=1.0, neginf=0.0)

    lat_x = clamp_lattice_latent(lat_x, lattice_repr=lattice_repr)
    type_x = type_x.clamp(min=-50.0, max=50.0)

    return {"type": type_x, "frac": frac_x, "lat": lat_x}
