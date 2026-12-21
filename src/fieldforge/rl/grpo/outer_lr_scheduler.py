"""Outer-iteration learning-rate schedules for GRPO experiments."""

from __future__ import annotations

from collections import deque
from typing import Any, Iterable, Mapping


def _parse_csv_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


class OuterLRScheduler:
    """Set one base LR per outer GRPO iteration and preserve resume state."""

    def __init__(
        self,
        optimizer,
        *,
        mode: str,
        base_lr: float,
        max_iters: int,
        stage_boundaries: str = "200,250",
        stage_values: str = "1e-4,3e-5,1e-5",
        peak_lr: float = 1e-4,
        peak_iter: int = 210,
        end_lr: float = 1e-5,
        adaptive_min_lr: float = 1e-5,
        adaptive_max_lr: float = 1e-4,
        adaptive_late_cap: float = 3e-5,
        adaptive_late_iter: int = 250,
        adaptive_cooldown: int = 10,
    ) -> None:
        if base_lr <= 0 or max_iters <= 0:
            raise ValueError("base_lr and max_iters must be positive")
        if mode not in {"constant", "staged", "linear_peak", "kl_adaptive"}:
            raise ValueError(f"unknown outer LR schedule: {mode}")
        self.optimizer = optimizer
        self.mode = mode
        self.base_lr = float(base_lr)
        self.max_iters = int(max_iters)
        self.group_scales = [
            float(group["lr"]) / self.base_lr for group in optimizer.param_groups
        ]
        self.stage_boundaries = _parse_csv_ints(stage_boundaries)
        self.stage_values = _parse_csv_floats(stage_values)
        if len(self.stage_values) != len(self.stage_boundaries) + 1:
            raise ValueError("stage values must have exactly one more item than boundaries")
        if any(boundary <= 0 for boundary in self.stage_boundaries):
            raise ValueError("stage boundaries must be positive")
        if self.stage_boundaries != sorted(self.stage_boundaries):
            raise ValueError("stage boundaries must be sorted")
        if any(value <= 0 for value in self.stage_values):
            raise ValueError("stage learning rates must be positive")
        self.peak_lr = float(peak_lr)
        self.peak_iter = int(peak_iter)
        self.end_lr = float(end_lr)
        if self.mode == "linear_peak" and not 1 <= self.peak_iter <= self.max_iters:
            raise ValueError("peak_iter must be in [1, max_iters]")
        if min(self.peak_lr, self.end_lr) <= 0:
            raise ValueError("peak and end learning rates must be positive")

        self.adaptive_min_lr = float(adaptive_min_lr)
        self.adaptive_max_lr = float(adaptive_max_lr)
        self.adaptive_late_cap = float(adaptive_late_cap)
        self.adaptive_late_iter = int(adaptive_late_iter)
        self.adaptive_cooldown = int(adaptive_cooldown)
        if not 0 < self.adaptive_min_lr <= self.adaptive_max_lr:
            raise ValueError("adaptive LR bounds are invalid")
        if self.adaptive_late_cap <= 0 or self.adaptive_cooldown < 0:
            raise ValueError("adaptive late cap/cooldown is invalid")
        self.current_lr = min(max(self.base_lr, self.adaptive_min_lr), self.adaptive_max_lr)
        self.recent_instability: deque[bool] = deque(maxlen=10)
        self.stable_iters = 0
        self.cooldown_remaining = 0
        self.last_completed_iter = 0

    def _set_base_lr(self, value: float) -> float:
        self.current_lr = float(value)
        for group, scale in zip(self.optimizer.param_groups, self.group_scales):
            group["lr"] = self.current_lr * scale
        return self.current_lr

    def lr_for_iter(self, outer_iter: int) -> float:
        """Return the base LR for a zero-based outer iteration."""
        if self.mode == "constant":
            return self.base_lr
        if self.mode == "staged":
            completed = outer_iter
            for boundary, value in zip(self.stage_boundaries, self.stage_values):
                if completed < boundary:
                    return value
            return self.stage_values[-1]
        if self.mode == "linear_peak":
            update_number = outer_iter + 1
            if update_number <= self.peak_iter:
                fraction = (update_number - 1) / max(1, self.peak_iter - 1)
                return self.base_lr + fraction * (self.peak_lr - self.base_lr)
            fraction = (update_number - self.peak_iter) / max(
                1, self.max_iters - self.peak_iter
            )
            return self.peak_lr + fraction * (self.end_lr - self.peak_lr)
        value = self.current_lr
        if outer_iter >= self.adaptive_late_iter:
            value = min(value, self.adaptive_late_cap)
        return value

    def begin_iter(self, outer_iter: int) -> float:
        return self._set_base_lr(self.lr_for_iter(outer_iter))

    def observe(self, completed_iter: int, epoch_diagnostics: Iterable[Mapping[str, Any]]) -> dict:
        """Update KL-adaptive state after an outer iteration."""
        diagnostics = list(epoch_diagnostics)
        max_kl = max((float(item.get("anchor_kl", 0.0)) for item in diagnostics), default=0.0)
        max_clip = max((float(item.get("clipfrac", 0.0)) for item in diagnostics), default=0.0)
        event = max_kl > 5.0 or max_clip > 0.8
        self.last_completed_iter = int(completed_iter)
        action = "hold"

        if self.mode == "kl_adaptive":
            self.recent_instability.append(event)
            self.stable_iters = self.stable_iters + 1 if max_kl < 1.0 and max_clip < 0.3 else 0
            if self.cooldown_remaining > 0:
                self.cooldown_remaining -= 1
            elif max_kl > 10.0:
                self.current_lr = max(self.adaptive_min_lr, self.current_lr * 0.5)
                self.cooldown_remaining = self.adaptive_cooldown
                action = "halve_kl_gt_10"
            elif sum(self.recent_instability) >= 2:
                self.current_lr = max(self.adaptive_min_lr, self.current_lr * 0.7)
                self.recent_instability.clear()
                self.cooldown_remaining = self.adaptive_cooldown
                action = "reduce_repeated_instability"
            elif self.stable_iters >= 20:
                self.current_lr = min(self.adaptive_max_lr, self.current_lr * 1.1)
                self.stable_iters = 0
                self.cooldown_remaining = self.adaptive_cooldown
                action = "increase_stable_window"
            if completed_iter >= self.adaptive_late_iter:
                capped = min(self.current_lr, self.adaptive_late_cap)
                if capped != self.current_lr:
                    action = "late_cap"
                self.current_lr = capped

        return {
            "mode": self.mode,
            "completed_iter": int(completed_iter),
            "max_anchor_kl": max_kl,
            "max_clipfrac": max_clip,
            "instability_event": event,
            "action": action,
            "next_lr": self.current_lr if self.mode == "kl_adaptive" else None,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "current_lr": self.current_lr,
            "recent_instability": list(self.recent_instability),
            "stable_iters": self.stable_iters,
            "cooldown_remaining": self.cooldown_remaining,
            "last_completed_iter": self.last_completed_iter,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("mode") != self.mode:
            raise ValueError(
                f"scheduler mode mismatch: saved={state.get('mode')} current={self.mode}"
            )
        self.current_lr = float(state["current_lr"])
        self.recent_instability = deque(
            (bool(value) for value in state.get("recent_instability", [])), maxlen=10
        )
        self.stable_iters = int(state.get("stable_iters", 0))
        self.cooldown_remaining = int(state.get("cooldown_remaining", 0))
        self.last_completed_iter = int(state.get("last_completed_iter", 0))
        self._set_base_lr(self.current_lr)
