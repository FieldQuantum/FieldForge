"""Cross-batch element-distribution reward with candidate-level credit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from pymatgen.core import Element


DEFAULT_MAX_Z = 95


def adaptive_constraint_scale(
    top4: float,
    *,
    warning: float = 0.45,
    hard: float = 0.50,
    catastrophic: float = 0.60,
) -> float:
    """Piecewise-linear anti-collapse multiplier from population Top4 mass."""
    value = float(top4)
    if not 0.0 <= warning < hard < catastrophic <= 1.0:
        raise ValueError("invalid adaptive element-coverage thresholds")
    if value <= warning:
        return 0.0
    if value < hard:
        return 0.5 * (value - warning) / (hard - warning)
    if value < catastrophic:
        return 0.5 + 0.5 * (value - hard) / (catastrophic - hard)
    return 1.0


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).copy()
    values[~np.isfinite(values)] = 0.0
    values = np.clip(values, 0.0, None)
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("element distribution has no positive mass")
    return values / total


def structure_presence_vectors(
    structures: Sequence[Any], *, max_z: int = DEFAULT_MAX_Z
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-structure normalized presence vectors and a validity mask."""
    vectors = np.zeros((len(structures), max_z), dtype=np.float64)
    valid = np.zeros(len(structures), dtype=bool)
    for index, structure in enumerate(structures):
        if structure is None:
            continue
        try:
            atomic_numbers = {
                int(site.specie.Z)
                for site in structure
                if 1 <= int(site.specie.Z) <= max_z
            }
        except Exception:
            continue
        if not atomic_numbers:
            continue
        mass = 1.0 / len(atomic_numbers)
        for atomic_number in atomic_numbers:
            vectors[index, atomic_number - 1] = mass
        valid[index] = True
    return vectors, valid


def structure_atom_count_vectors(
    structures: Sequence[Any], *, max_z: int = DEFAULT_MAX_Z
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-structure atom-count vectors and a validity mask."""
    vectors = np.zeros((len(structures), max_z), dtype=np.float64)
    valid = np.zeros(len(structures), dtype=bool)
    for index, structure in enumerate(structures):
        if structure is None:
            continue
        try:
            atomic_numbers = [
                int(site.specie.Z)
                for site in structure
                if 1 <= int(site.specie.Z) <= max_z
            ]
        except Exception:
            continue
        if not atomic_numbers:
            continue
        for atomic_number in atomic_numbers:
            vectors[index, atomic_number - 1] += 1.0
        valid[index] = True
    return vectors, valid


def token_presence_distribution(
    items: Iterable[Mapping[str, Any]], *, max_z: int = DEFAULT_MAX_Z
) -> np.ndarray:
    """Build the fixed target distribution from tokenized reference items."""
    total = np.zeros(max_z, dtype=np.float64)
    count = 0
    for item in items:
        atomic_numbers = torch.as_tensor(item["A0"]).reshape(-1)
        pad_mask = torch.as_tensor(item["pad_mask"], dtype=torch.bool).reshape(-1)
        present = {
            int(value)
            for value in atomic_numbers[~pad_mask].tolist()
            if 1 <= int(value) <= max_z
        }
        if not present:
            continue
        mass = 1.0 / len(present)
        for atomic_number in present:
            total[atomic_number - 1] += mass
        count += 1
    if count == 0:
        raise ValueError("reference tokens contain no valid element compositions")
    return _normalize(total)


def token_atom_distribution(
    items: Iterable[Mapping[str, Any]], *, max_z: int = DEFAULT_MAX_Z
) -> np.ndarray:
    """Build the global atom-count target used by strict element audits."""
    total = np.zeros(max_z, dtype=np.float64)
    count = 0
    for item in items:
        atomic_numbers = torch.as_tensor(item["A0"]).reshape(-1)
        pad_mask = torch.as_tensor(item["pad_mask"], dtype=torch.bool).reshape(-1)
        values = [
            int(value)
            for value in atomic_numbers[~pad_mask].tolist()
            if 1 <= int(value) <= max_z
        ]
        if not values:
            continue
        for atomic_number in values:
            total[atomic_number - 1] += 1.0
        count += 1
    if count == 0:
        raise ValueError("reference tokens contain no valid element compositions")
    return _normalize(total)


def sample_presence_distribution(
    path: str | Path, *, max_z: int = DEFAULT_MAX_Z
) -> np.ndarray:
    """Build a structure-normalized presence distribution from saved samples."""
    samples = torch.load(path, map_location="cpu", weights_only=False)
    return token_presence_distribution(samples, max_z=max_z)


def sample_atom_distribution(
    path: str | Path, *, max_z: int = DEFAULT_MAX_Z
) -> np.ndarray:
    """Build a global atom-count distribution from saved samples."""
    samples = torch.load(path, map_location="cpu", weights_only=False)
    return token_atom_distribution(samples, max_z=max_z)


def audit_presence_distribution(
    path: str | Path, label: str, *, max_z: int = DEFAULT_MAX_Z
) -> np.ndarray:
    """Load a normalized presence distribution from an element-audit JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else [payload]
    matches = [row for row in rows if row.get("label") == label]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one element-audit row {label!r}, found {len(matches)}"
        )
    row = matches[0]
    distribution = np.zeros(max_z, dtype=np.float64)
    for element in row.get("elements", []):
        atomic_number = int(Element(element["element"]).Z)
        if 1 <= atomic_number <= max_z:
            distribution[atomic_number - 1] = float(element["structures"])
    return _normalize(distribution)


def js_divergence(left: np.ndarray, right: np.ndarray) -> float:
    """Natural-log Jensen-Shannon divergence between probability vectors."""
    left = _normalize(left)
    right = _normalize(right)
    midpoint = 0.5 * (left + right)

    def kl(values: np.ndarray) -> float:
        mask = values > 0.0
        return float(np.sum(values[mask] * np.log(values[mask] / midpoint[mask])))

    return 0.5 * (kl(left) + kl(right))


class ElementCoverageEMA:
    """Score each candidate by its marginal JS improvement, then update an EMA."""

    STATE_VERSION = 2

    def __init__(
        self,
        target_distribution: np.ndarray,
        initial_distribution: np.ndarray,
        *,
        decay: float = 0.95,
        reward_scale: float = 1.0,
        mode: str = "presence",
        js_coef: float = 1.0,
        top1_coef: float = 0.0,
        top4_coef: float = 0.0,
        top1_limit: float = 0.20,
        top4_limit: float = 0.50,
        max_z: int = DEFAULT_MAX_Z,
    ) -> None:
        if not 0.0 <= float(decay) < 1.0:
            raise ValueError("element coverage EMA decay must be in [0, 1)")
        if float(reward_scale) <= 0.0:
            raise ValueError("element coverage reward scale must be positive")
        self.max_z = int(max_z)
        self.target = _normalize(np.asarray(target_distribution, dtype=np.float64))
        self.ema = _normalize(np.asarray(initial_distribution, dtype=np.float64))
        if self.target.shape != (self.max_z,) or self.ema.shape != (self.max_z,):
            raise ValueError("element coverage distributions have an invalid shape")
        self.decay = float(decay)
        self.reward_scale = float(reward_scale)
        if mode not in {"presence", "atom"}:
            raise ValueError("element coverage mode must be presence or atom")
        if min(js_coef, top1_coef, top4_coef) < 0.0:
            raise ValueError("element coverage objective coefficients must be non-negative")
        if not 0.0 < top1_limit <= top4_limit <= 1.0:
            raise ValueError("invalid element concentration limits")
        self.mode = mode
        self.js_coef = float(js_coef)
        self.top1_coef = float(top1_coef)
        self.top4_coef = float(top4_coef)
        self.top1_limit = float(top1_limit)
        self.top4_limit = float(top4_limit)
        self.updates = 0

    def _objective(self, distribution: np.ndarray) -> float:
        values = _normalize(distribution)
        sorted_mass = np.sort(values)[::-1]
        top1_excess = max(float(sorted_mass[0]) - self.top1_limit, 0.0)
        top4_excess = max(float(sorted_mass[:4].sum()) - self.top4_limit, 0.0)
        return (
            self.js_coef * js_divergence(values, self.target)
            + self.top1_coef * top1_excess * top1_excess
            + self.top4_coef * top4_excess * top4_excess
        )

    def score_and_update(
        self,
        structures: Sequence[Any],
        *,
        finite_mask: Sequence[bool] | np.ndarray | None = None,
    ) -> tuple[torch.Tensor, dict[str, float | int]]:
        vector_fn = (
            structure_presence_vectors
            if self.mode == "presence"
            else structure_atom_count_vectors
        )
        vectors, valid = vector_fn(structures, max_z=self.max_z)
        if finite_mask is not None:
            finite = np.asarray(finite_mask, dtype=bool)
            if finite.shape != valid.shape:
                raise ValueError("element coverage finite mask has the wrong shape")
            valid &= finite
        indices = np.flatnonzero(valid)
        rewards = np.zeros(len(structures), dtype=np.float32)
        js_before = js_divergence(self.ema, self.target)

        if indices.size:
            batch_vectors = vectors[indices]
            batch_distribution = _normalize(batch_vectors.sum(axis=0))
            effective_batches = max(self.decay / max(1.0 - self.decay, 1e-12), 1.0)
            batch_mass = float(batch_vectors.sum())
            history_unit_mass = (
                float(indices.size) if self.mode == "presence" else batch_mass
            )
            history_mass = effective_batches * history_unit_mass
            full_mass = self.ema * history_mass + batch_vectors.sum(axis=0)
            full_distribution = _normalize(full_mass)
            full_objective = self._objective(full_distribution)
            total_mass = history_mass + batch_mass
            for index in indices:
                without_distribution = _normalize(full_mass - vectors[index])
                marginal = total_mass * (
                    self._objective(without_distribution) - full_objective
                )
                rewards[index] = np.float32(
                    np.clip(self.reward_scale * marginal, -1.0, 1.0)
                )
            self.ema = _normalize(
                self.decay * self.ema + (1.0 - self.decay) * batch_distribution
            )
            self.updates += 1

        positive = self.ema[self.ema > 0.0]
        entropy = -float(np.sum(positive * np.log(positive)))
        sorted_mass = np.sort(self.ema)[::-1]
        diagnostics: dict[str, float | int | str] = {
            "valid_structures": int(indices.size),
            "ema_updates": int(self.updates),
            "js_before": float(js_before),
            "js_after": float(js_divergence(self.ema, self.target)),
            "ema_top1": float(sorted_mass[0]),
            "ema_top4": float(sorted_mass[:4].sum()),
            "ema_effective_elements": float(math.exp(entropy)),
            "mode": self.mode,
            "objective": float(self._objective(self.ema)),
            "reward_mean": float(rewards.mean()) if rewards.size else 0.0,
            "reward_std": float(rewards.std()) if rewards.size else 0.0,
        }
        return torch.from_numpy(rewards), diagnostics

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": self.STATE_VERSION,
            "max_z": self.max_z,
            "target": self.target.copy(),
            "ema": self.ema.copy(),
            "decay": self.decay,
            "reward_scale": self.reward_scale,
            "mode": self.mode,
            "js_coef": self.js_coef,
            "top1_coef": self.top1_coef,
            "top4_coef": self.top4_coef,
            "top1_limit": self.top1_limit,
            "top4_limit": self.top4_limit,
            "updates": self.updates,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        version = int(state.get("version", 0))
        if version not in {1, self.STATE_VERSION}:
            raise ValueError("unsupported element coverage state version")
        if int(state["max_z"]) != self.max_z:
            raise ValueError("element coverage max_z changed during resume")
        if not np.allclose(np.asarray(state["target"]), self.target, atol=0.0, rtol=0.0):
            raise ValueError("element coverage target changed during resume")
        if float(state["decay"]) != self.decay:
            raise ValueError("element coverage EMA decay changed during resume")
        if float(state["reward_scale"]) != self.reward_scale:
            raise ValueError("element coverage reward scale changed during resume")
        expected = {
            "mode": self.mode,
            "js_coef": self.js_coef,
            "top1_coef": self.top1_coef,
            "top4_coef": self.top4_coef,
            "top1_limit": self.top1_limit,
            "top4_limit": self.top4_limit,
        }
        defaults = {
            "mode": "presence",
            "js_coef": 1.0,
            "top1_coef": 0.0,
            "top4_coef": 0.0,
            "top1_limit": 0.20,
            "top4_limit": 0.50,
        }
        for key, value in expected.items():
            saved = state.get(key, defaults[key])
            if saved != value:
                raise ValueError(f"element coverage {key} changed during resume")
        self.ema = _normalize(np.asarray(state["ema"], dtype=np.float64))
        self.updates = int(state["updates"])
