#!/usr/bin/env python3
"""Validate and summarize matched SFT-backbone AA0/AA4 strict-625 results."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def normalized(metrics: dict[str, object]) -> dict[str, float | int]:
    total = int(metrics["total"])
    if total != 625 or int(metrics["cif_count"]) != 625:
        raise ValueError(f"expected exact 625, found total={total}")
    counts = {
        "valid": int(metrics["valid"]),
        "stable": int(metrics["stable"]),
        "metastable": int(metrics["metastable_inclusive"]),
        "sun": int(metrics["sun_count"]),
        "msun": int(metrics["msun_count"]),
    }
    counts["combined"] = counts["sun"] + counts["msun"]
    return {
        "total": total,
        **{f"{name}_count": value for name, value in counts.items()},
        **{name: value / total for name, value in counts.items()},
        "mean_ehull_mace": float(metrics["mean_ehull_mace"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    actual_sha = sha256(checkpoint)
    if actual_sha != args.expected_sha256:
        raise SystemExit("backbone SHA256 mismatch")

    results: dict[str, dict[str, float | int]] = {}
    for aa in (0, 4):
        marker = args.baseline_root / f"aa{aa}" / "STRICT_COMPLETE.json"
        payload = json.loads(marker.read_text(encoding="utf-8"))
        label = f"SFT_BASE_AA{aa}"
        if set(payload.get("candidates", {})) != {label}:
            raise SystemExit(f"invalid candidate set in {marker}")
        metrics = payload["candidates"][label]
        bound = signature(Path(str(metrics["input_signature"])))
        if Path(bound["checkpoint"]).resolve() != checkpoint:
            raise SystemExit(f"checkpoint path mismatch in AA{aa}")
        if bound["checkpoint_sha256"] != actual_sha:
            raise SystemExit(f"checkpoint SHA mismatch in AA{aa}")
        expected = {
            "sample_mode": "ema",
            "sample_seed": "21793",
            "num_samples": "2500",
            "relax_request": "650",
            "signature_version": "3",
            "relax_steps": "200",
            "rf_num_steps": "150",
            "rf_aa_coords": str(aa),
            "rf_aa_lattice": "0",
        }
        for key, value in expected.items():
            actual = bound[key]
            if key.startswith("rf_aa_"):
                if not math.isclose(float(actual), float(value), rel_tol=0, abs_tol=1e-12):
                    raise SystemExit(f"AA{aa} signature mismatch: {key}={actual}")
            elif actual != value:
                raise SystemExit(f"AA{aa} signature mismatch: {key}={actual}")
        results[str(aa)] = normalized(metrics)

    summary = {
        "schema_version": 1,
        "experiment": "DNG-FF-25k SFT EMA matched AA0/AA4 strict625 baseline",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": actual_sha,
        "selection": "none",
        "results": results,
    }
    atomic_write(
        args.baseline_root / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )
    lines = [
        "# SFT EMA backbone: matched AA0/AA4 strict-625",
        "",
        "The same checkpoint is evaluated at both inference settings; no selection is performed.",
        "",
        "| setting | Valid | Stable | Metastable | MSUN | SUN | Combined |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for aa in (0, 4):
        row = results[str(aa)]
        lines.append(
            f"| AA{aa} | {row['valid']:.4f} | {row['stable']:.4f} | "
            f"{row['metastable']:.4f} | {row['msun']:.4f} | "
            f"{row['sun']:.4f} | {row['combined']:.4f} |"
        )
    atomic_write(args.baseline_root / "results.md", "\n".join(lines) + "\n")
    atomic_write(
        args.baseline_root / "BASELINE_COMPLETE",
        f"checkpoint_sha256={actual_sha}\naa_values=0,4\n",
    )
    print(f"[baseline-summary] {args.baseline_root / 'results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
