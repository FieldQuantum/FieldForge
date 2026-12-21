#!/usr/bin/env python3
"""Strict validation and normalization of LeMatBench MACE result JSON files."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any


_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


class ResultValidationError(ValueError):
    """Raised when an evaluation artifact is incomplete or scientifically invalid."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cif_content_fingerprint(directory: Path) -> str:
    """Match the filename/content fingerprint emitted by the shell evaluator."""

    files = sorted(
        (path for path in directory.glob("*.cif") if path.is_file()),
        key=lambda path: path.name.encode(),
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{sha256_file(path)}  ./{path.name}\n".encode())
    return digest.hexdigest()


def _named_count(text: str, name: str) -> int:
    match = re.search(rf"'{re.escape(name)}':\s*(\d+)", text)
    if match is None:
        raise ResultValidationError(f"missing {name} in SUN result")
    return int(match.group(1))


def parse_mace_result(
    path: Path,
    *,
    expected_total: int,
    minimum_coverage: float = 0.8,
) -> dict[str, Any]:
    """Validate one raw result and return metrics normalized over all inputs."""

    path = path.resolve()
    if not path.is_file():
        raise ResultValidationError(f"missing result JSON: {path}")
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ResultValidationError(f"invalid result JSON {path}: {error}") from error

    filtering = payload.get("validity_filtering", {})
    try:
        total = int(filtering.get("total_input_structures", 0))
        valid = int(filtering.get("valid_structures", 0))
        valid_rate = float(filtering.get("validity_rate", float("nan")))
    except (TypeError, ValueError) as error:
        raise ResultValidationError(f"malformed validity block in {path}") from error
    if total != expected_total:
        raise ResultValidationError(f"expected {expected_total} inputs, found {total}")
    if not 0 < valid <= total:
        raise ResultValidationError(f"invalid valid count {valid}/{total}")
    expected_valid_rate = valid / total
    if not math.isfinite(valid_rate) or not math.isclose(
        valid_rate, expected_valid_rate, rel_tol=0.0, abs_tol=1e-8
    ):
        raise ResultValidationError(
            f"validity rate {valid_rate} disagrees with {valid}/{total}"
        )

    results = payload.get("results", {})
    stability = str(results.get("stability", ""))
    sun = str(results.get("sun", ""))
    mean_match = re.search(
        rf"'mean_e_above_hull_mace':\s*(?:np\.float64\()?({_FLOAT}|nan)",
        stability,
    )
    count_match = re.search(r"'n_valid_structures_mace':\s*(\d+)", stability)
    if mean_match is None or count_match is None:
        raise ResultValidationError("missing MACE mean/count in stability result")
    mean_ehull = float(mean_match.group(1))
    mace_count = int(count_match.group(1))
    required_count = math.ceil(minimum_coverage * valid)
    if not math.isfinite(mean_ehull):
        raise ResultValidationError("non-finite MACE E-hull mean")
    if not 0 <= mace_count <= valid or mace_count < required_count:
        raise ResultValidationError(
            f"MACE coverage {mace_count}/{valid} is below {minimum_coverage:.3f}"
        )

    stable = _named_count(sun, "stable_count")
    metastable = _named_count(sun, "metastable_count")
    sun_count = _named_count(sun, "sun_count")
    msun_count = _named_count(sun, "msun_count")
    failed = _named_count(sun, "failed_count")
    counts = (stable, metastable, sun_count, msun_count, failed)
    if any(value < 0 or value > valid for value in counts):
        raise ResultValidationError(f"SUN count outside [0, {valid}]: {counts}")
    if sun_count > stable or msun_count > metastable:
        raise ResultValidationError("SUN/MSUN count exceeds its thermodynamic parent set")
    if stable + metastable > valid:
        raise ResultValidationError("stable + metastable exceeds valid structures")

    return {
        "schema_version": 1,
        "result": str(path),
        "result_sha256": sha256_file(path),
        "total": total,
        "valid": valid,
        "valid_rate_total": expected_valid_rate,
        "mace_hull_valid": mace_count,
        "mace_hull_coverage": mace_count / valid,
        "mean_ehull_mace": mean_ehull,
        "stable": stable,
        "metastable_inclusive": metastable,
        "sun_count": sun_count,
        "msun_count": msun_count,
        "failed_count": failed,
        "sun_rate_total": sun_count / total,
        "msun_rate_total": msun_count / total,
        "combined_rate_total": (sun_count + msun_count) / total,
    }


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise ResultValidationError(f"missing acceptance record: {path}")
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values
