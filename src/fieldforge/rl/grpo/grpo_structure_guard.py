"""Numerical structure guard for MLIP-backed GRPO rewards.

The guard runs before a generated structure reaches NequIP/torch-sim.  It is
deliberately limited to numerical pathologies and atom overlap; it does not try
to decide whether a chemically unusual structure deserves a good reward.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class StructureGuardConfig:
    """Conservative thresholds for structures passed to an MLIP relaxer."""

    min_interatomic_distance: float = 0.5
    min_volume: float = 1.0e-3
    min_volume_per_atom: float = 1.0e-3
    min_lattice_singular_value: float = 1.0e-3
    max_lattice_condition_number: float = 1.0e6
    min_normalized_gram_determinant: float = 1.0e-8

    def __post_init__(self) -> None:
        nonnegative = {
            "min_interatomic_distance": self.min_interatomic_distance,
            "min_volume": self.min_volume,
            "min_volume_per_atom": self.min_volume_per_atom,
            "min_lattice_singular_value": self.min_lattice_singular_value,
            "min_normalized_gram_determinant": self.min_normalized_gram_determinant,
        }
        for name, value in nonnegative.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
        if (not np.isfinite(self.max_lattice_condition_number)
                or self.max_lattice_condition_number <= 0.0):
            raise ValueError(
                "max_lattice_condition_number must be finite and positive, got "
                f"{self.max_lattice_condition_number}"
            )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class StructureGuardResult:
    """Guard decision plus metrics retained for diagnostics."""

    accepted: bool
    reasons: tuple[str, ...]
    natoms: int
    volume: float
    volume_per_atom: float
    min_lattice_singular_value: float
    lattice_condition_number: float
    normalized_gram_determinant: float
    min_interatomic_distance: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _failed_result(reason: str, *, natoms: int = 0) -> StructureGuardResult:
    return StructureGuardResult(
        accepted=False,
        reasons=(reason,),
        natoms=natoms,
        volume=float("nan"),
        volume_per_atom=float("nan"),
        min_lattice_singular_value=float("nan"),
        lattice_condition_number=float("inf"),
        normalized_gram_determinant=float("nan"),
        min_interatomic_distance=None,
    )


def check_structure_for_relaxation(
    structure: Any,
    config: StructureGuardConfig | None = None,
) -> StructureGuardResult:
    """Return whether ``structure`` is numerically safe to send to an MLIP.

    A one-atom structure intentionally skips the pair-distance test, but it must
    still pass every lattice test.  This closes the historical loophole where a
    singleton was assigned an artificial infinite minimum distance and a nearly
    singular cell could enter torch-sim.
    """

    cfg = config or StructureGuardConfig()
    if structure is None:
        return _failed_result("missing_structure")

    try:
        natoms = int(len(structure))
    except Exception:
        return _failed_result("unreadable_structure")
    if natoms <= 0:
        return _failed_result("empty_structure", natoms=natoms)

    try:
        lattice = np.asarray(structure.lattice.matrix, dtype=np.float64)
        frac_coords = np.asarray(structure.frac_coords, dtype=np.float64)
    except Exception:
        return _failed_result("unreadable_geometry", natoms=natoms)
    if lattice.shape != (3, 3) or frac_coords.shape != (natoms, 3):
        return _failed_result("invalid_geometry_shape", natoms=natoms)
    if not np.isfinite(lattice).all():
        return _failed_result("nonfinite_lattice", natoms=natoms)
    if not np.isfinite(frac_coords).all():
        return _failed_result("nonfinite_fractional_coordinates", natoms=natoms)

    try:
        singular_values = np.linalg.svd(lattice, compute_uv=False)
        min_singular = float(singular_values[-1])
        max_singular = float(singular_values[0])
        condition = (
            float(max_singular / min_singular)
            if min_singular > 0.0 else float("inf")
        )
        volume = float(abs(np.linalg.det(lattice)))
        volume_per_atom = float(volume / natoms)

        lengths = np.linalg.norm(lattice, axis=1)
        if np.any(lengths <= 0.0):
            normalized_gram_det = 0.0
        else:
            normalized = (lattice @ lattice.T) / np.outer(lengths, lengths)
            normalized_gram_det = float(np.linalg.det(normalized))
            # Roundoff can produce a tiny negative determinant at singularity.
            if -1.0e-12 < normalized_gram_det < 0.0:
                normalized_gram_det = 0.0
    except (FloatingPointError, ValueError, np.linalg.LinAlgError):
        return _failed_result("lattice_linear_algebra_failure", natoms=natoms)

    min_distance: float | None = None
    distance_failed = False
    if natoms >= 2:
        try:
            distance_matrix = np.asarray(structure.distance_matrix, dtype=np.float64)
            upper = distance_matrix[np.triu_indices(natoms, k=1)]
            if upper.size == 0 or not np.isfinite(upper).all():
                distance_failed = True
            else:
                min_distance = float(upper.min())
        except Exception:
            distance_failed = True

    reasons: list[str] = []
    if not np.isfinite(volume) or volume < cfg.min_volume:
        reasons.append("volume_below_minimum")
    if not np.isfinite(volume_per_atom) or volume_per_atom < cfg.min_volume_per_atom:
        reasons.append("volume_per_atom_below_minimum")
    if not np.isfinite(min_singular) or min_singular < cfg.min_lattice_singular_value:
        reasons.append("lattice_singular_value_below_minimum")
    if not np.isfinite(condition) or condition > cfg.max_lattice_condition_number:
        reasons.append("lattice_condition_number_above_maximum")
    if (not np.isfinite(normalized_gram_det)
            or normalized_gram_det < cfg.min_normalized_gram_determinant):
        reasons.append("normalized_gram_determinant_below_minimum")
    if distance_failed:
        reasons.append("interatomic_distance_failure")
    elif (min_distance is not None
          and min_distance < cfg.min_interatomic_distance):
        reasons.append("interatomic_distance_below_minimum")

    return StructureGuardResult(
        accepted=not reasons,
        reasons=tuple(reasons),
        natoms=natoms,
        volume=volume,
        volume_per_atom=volume_per_atom,
        min_lattice_singular_value=min_singular,
        lattice_condition_number=condition,
        normalized_gram_determinant=normalized_gram_det,
        min_interatomic_distance=min_distance,
    )


def summarize_guard_results(
    results: Iterable[StructureGuardResult],
) -> dict[str, Any]:
    """Build a JSON-safe aggregate used in heartbeats and run diagnostics."""

    items = list(results)
    reason_counts: Counter[str] = Counter()
    for result in items:
        reason_counts.update(result.reasons)
    accepted = sum(result.accepted for result in items)
    return {
        "total": len(items),
        "accepted": int(accepted),
        "rejected": int(len(items) - accepted),
        "reason_counts": dict(sorted(reason_counts.items())),
    }
