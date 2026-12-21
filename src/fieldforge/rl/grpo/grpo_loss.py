"""GRPO advantage + clipped policy-gradient loss (Phase 1 core math).

Trajectory-level GRPO: one scalar log-prob per sample (sum over SDE steps, from
`recompute_trajectory_logprob`). No value network — the per-group reward mean is
the baseline (that's the "group relative" in GRPO).

    advantage_i = (r_i - mean_group) / (std_group + eps)
    ratio_i     = exp(logp_new_i - logp_old_i)
    L_pg        = -E[min(ratio·A, clip(ratio, 1±ε)·A)]          # PPO clip
    L_kl        = E[exp(Δ) - Δ - 1],  Δ = logp_ref - logp_new   # k3 KL ≥ 0
    L           = L_pg + kl_coef · L_kl
"""
from __future__ import annotations

import torch


def group_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Group-relative standardized advantages.

    Args:
        rewards: (B,) per-sample scalar reward.
        group_ids: (B,) int group label; samples with the same id are normalized
            together. None → the whole batch is one group.
        eps: std floor.

    Returns:
        (B,) advantages, zero-mean (per group).
    """
    rewards = rewards.to(torch.float32)
    if group_ids is None:
        adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)
        return adv
    adv = torch.empty_like(rewards)
    for g in torch.unique(group_ids):
        m = group_ids == g
        r = rewards[m]
        adv[m] = (r - r.mean()) / (r.std(unbiased=False) + eps)
    return adv


def grpo_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.0,
    logp_ref: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Clipped GRPO/PPO loss at trajectory level.

    Args:
        logp_new: (B,) current-policy trajectory log-prob (WITH grad).
        logp_old: (B,) behavior-policy log-prob at rollout time (detached).
        advantages: (B,) group-relative advantages (detached).
        clip_eps: PPO clip range.
        kl_coef: weight on KL-to-ref penalty (0 disables).
        logp_ref: (B,) frozen-ref log-prob (detached); required if kl_coef>0.

    Returns:
        {"loss", "pg_loss", "kl", "clipfrac", "ratio_mean"}.
    """
    logp_old = logp_old.detach()
    advantages = advantages.detach()
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    pg_loss = -torch.min(unclipped, clipped).mean()

    kl = torch.zeros((), device=logp_new.device, dtype=logp_new.dtype)
    if kl_coef > 0.0:
        if logp_ref is None:
            raise ValueError("kl_coef>0 requires logp_ref.")
        delta = logp_ref.detach() - logp_new  # Δ
        kl = (torch.exp(delta) - delta - 1.0).mean()  # k3 estimator, ≥0

    loss = pg_loss + kl_coef * kl
    with torch.no_grad():
        clipfrac = (torch.abs(ratio - 1.0) > clip_eps).float().mean()
    return {
        "loss": loss,
        "pg_loss": pg_loss.detach(),
        "kl": kl.detach(),
        "clipfrac": clipfrac,
        "ratio_mean": ratio.mean().detach(),
    }


def grpo_loss_per_step(
    logp_new_steps: list[torch.Tensor],
    logp_old_steps: list[torch.Tensor],
    advantages: torch.Tensor,
    *,
    clip_eps: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Per-step (DDPO/FlowGRPO) clipped policy-gradient loss.

    Each step uses its own importance ratio ratio_i = exp(logp_new_i - logp_old_i); the PPO
    clip is applied **per step**; loss = -mean over (step, sample) of
    min(ratio_i·A, clip(ratio_i,1±ε)·A). The advantage A is trajectory-level
    (group-relative, one scalar per sample) and is broadcast to every step of that sample
    (the standard DDPO approximation, no per-step credit assignment).

    Why this replaces the trajectory-level grpo_loss: the trajectory-level form squeezes
    ~num_steps×D dims into a single ratio; normalize=true → a geometric-mean ratio plus a
    gradient strangled by 1/count (v30), normalize=false → exp(Σ over thousands of dims)
    explodes (v31). Per-step keeps the ratio within a single step (only ~D_i dims inside the
    exponent) → neither strangled nor exploding. With inner_epochs=1 every step has ratio≡1
    and the clip is a no-op, so it degenerates to REINFORCE + group baseline
    (gradient = -E[A·∇logp], still non-trivial) = an honest starting point.

    Args:
        logp_new_steps: list[(B,)] current-policy per-step logp (WITH grad).
        logp_old_steps: list[(B,)] behavior per-step logp (detached; aligned with and the
            same length as the above).
        advantages: (B,) trajectory-level group-relative advantage (detached).
        clip_eps: per-step PPO clip range.

    Returns:
        {"loss", "pg_loss", "clipfrac", "ratio_mean", "n_steps"}.
    """
    adv = advantages.detach()
    if len(logp_new_steps) == 0:
        z = torch.zeros((), device=adv.device, dtype=adv.dtype)
        return {"loss": z, "pg_loss": z.detach(), "clipfrac": z.detach(),
                "ratio_mean": torch.ones((), device=adv.device),
                "behavior_kl": z.detach(), "logratio_mean": z.detach(),
                "logratio_abs_mean": z.detach(), "n_steps": 0}
    per_step_loss: list[torch.Tensor] = []
    ratios: list[torch.Tensor] = []
    clipf: list[torch.Tensor] = []
    behavior_kls: list[torch.Tensor] = []
    logr: list[torch.Tensor] = []
    for lp_new_i, lp_old_i in zip(logp_new_steps, logp_old_steps):
        delta = torch.clamp(lp_new_i - lp_old_i.detach(), -10.0, 10.0)  # ±10 is only a numerical fallback
        ratio = torch.exp(delta)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        per_step_loss.append(-torch.min(unclipped, clipped))  # (B,)
        ratios.append(ratio)
        logr.append(delta)
        # Samples come from the behavior policy q.  The non-negative k3 form
        # exp(log p-log q)-1-(log p-log q) estimates KL(q || p) while being
        # much less cancellation-prone than -mean(log p-log q).
        behavior_kls.append(torch.exp(delta) - 1.0 - delta)
        with torch.no_grad():
            clipf.append((torch.abs(ratio - 1.0) > clip_eps).float())
    pg_loss = torch.stack(per_step_loss, dim=0).mean()  # mean over (step, sample)
    with torch.no_grad():
        ratio_mean = torch.stack(ratios, dim=0).mean()
        clipfrac = torch.stack(clipf, dim=0).mean()
        behavior_kl = torch.stack(behavior_kls, dim=0).mean()
        logratio = torch.stack(logr, dim=0)
    return {
        "loss": pg_loss,
        "pg_loss": pg_loss.detach(),
        "clipfrac": clipfrac,
        "ratio_mean": ratio_mean,
        "behavior_kl": behavior_kl,
        "logratio_mean": logratio.mean(),
        "logratio_abs_mean": logratio.abs().mean(),
        "n_steps": len(per_step_loss),
    }
