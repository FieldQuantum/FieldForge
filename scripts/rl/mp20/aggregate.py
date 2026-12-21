#!/usr/bin/env python3
"""Validate and summarize O06 AA4 selection plus matched AA0 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path


SEEDS = (42, 101, 157, 211)
ITERS = (10, 20, 30, 40)
RATE_FIELDS = ("valid", "stable", "metastable", "msun", "sun", "combined")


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


def mean_sd(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None}
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def normalized(metrics: dict[str, object]) -> dict[str, float | int]:
    total = int(metrics["total"])
    if total != 625 or int(metrics.get("cif_count", 625)) != 625:
        raise ValueError(f"non-strict result: total={total}")
    counts = {
        "valid": int(metrics["valid"]),
        "stable": int(metrics["stable"]),
        "metastable": int(metrics["metastable_inclusive"]),
        "msun": int(metrics["msun_count"]),
        "sun": int(metrics["sun_count"]),
    }
    counts["combined"] = counts["msun"] + counts["sun"]
    return {
        "total": total,
        **{f"{name}_count": value for name, value in counts.items()},
        **{name: value / total for name, value in counts.items()},
        "mean_ehull_mace": float(metrics["mean_ehull_mace"]),
    }


def read_manifest(path: Path) -> dict[str, Path]:
    rows: dict[str, Path] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if not fields or fields[0] in ("", "label") or fields[0].startswith("#"):
            continue
        if len(fields) < 2 or fields[0] in rows:
            raise ValueError(f"invalid manifest line: {line}")
        rows[fields[0]] = Path(fields[1]).resolve()
    return rows


def read_signature(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def validate_aa0_pair(
    group: Path,
    selected_checkpoint: Path,
    selected_sha: str,
) -> dict[str, float | int]:
    marker = group / "evaluation" / "rl_aa4selected_aa0" / "STRICT_COMPLETE.json"
    manifest_path = group / "manifests" / "rl_aa4selected_aa0.tsv"
    validation = json.loads(marker.read_text(encoding="utf-8"))
    candidates = validation.get("candidates", {})
    manifest = read_manifest(manifest_path)
    if len(candidates) != 1 or set(candidates) != set(manifest):
        raise ValueError(f"invalid matched AA0 candidate binding: {group}")
    label = next(iter(candidates))
    checkpoint = manifest[label]
    if checkpoint != selected_checkpoint or sha256(checkpoint) != selected_sha:
        raise ValueError(f"AA0 checkpoint differs from AA4-selected checkpoint: {group}")
    metrics = candidates[label]
    signature = read_signature(Path(str(metrics["input_signature"])))
    expected = {
        "checkpoint_sha256": selected_sha,
        "sample_mode": "regular",
        "sample_seed": "21793",
        "num_samples": "2500",
        "relax_request": "650",
        "signature_version": "3",
        "relax_steps": "200",
        "rf_num_steps": "150",
    }
    for key, value in expected.items():
        if signature.get(key) != value:
            raise ValueError(f"AA0 signature mismatch {key}: {group}")
    if not math.isclose(float(signature["rf_aa_coords"]), 0.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"AA0 schedule mismatch: {group}")
    if not math.isclose(float(signature["rf_aa_lattice"]), 0.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"AA0 lattice schedule mismatch: {group}")
    return normalized(metrics)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    aa4_points: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    missing: list[str] = []
    for seed in SEEDS:
        group = args.campaign_root / "groups" / f"O06_S{seed}"
        if not (group / "GROUP_COMPLETE").is_file():
            missing.append(f"O06_S{seed}")
            continue
        selection_path = group / "selection" / "rl_aa4" / "selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        protocol = selection.get("selection_protocol", {})
        if protocol.get("benchmark") != "strict625" or protocol.get("aa_coords") != 4:
            raise SystemExit(f"invalid AA4 strict625 protocol: {selection_path}")
        candidates = selection.get("candidates", [])
        if [int(row["iteration"]) for row in candidates] != list(ITERS):
            raise SystemExit(f"invalid AA4 iteration set: {selection_path}")
        for result in candidates:
            rates = normalized(result)
            aa4_points.append(
                {
                    "seed": seed,
                    "iteration": int(result["iteration"]),
                    **rates,
                    "checkpoint": result["checkpoint"],
                    "checkpoint_sha256": result["checkpoint_sha256"],
                }
            )

        winner = dict(selection["winner"])
        checkpoint = Path(str(winner["checkpoint"])).resolve()
        checkpoint_sha = str(winner["checkpoint_sha256"])
        if sha256(checkpoint) != checkpoint_sha:
            raise SystemExit(f"AA4-selected checkpoint SHA mismatch: {selection_path}")
        aa4 = normalized(winner)
        try:
            aa0 = validate_aa0_pair(group, checkpoint, checkpoint_sha)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
            raise SystemExit(f"invalid matched AA0 result for seed {seed}: {error}") from error
        paired.append(
            {
                "seed": seed,
                "selected_iteration": int(winner["iteration"]),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha,
                "aa0": aa0,
                "aa4": aa4,
            }
        )

    if missing and not args.allow_partial:
        raise SystemExit("missing complete groups: " + ",".join(missing))

    point_fields = (
        "seed", "iteration", "valid", "stable", "metastable", "msun", "sun",
        "combined", "mean_ehull_mace", "checkpoint", "checkpoint_sha256",
    )
    points_tsv = "\t".join(point_fields) + "\n"
    for row in aa4_points:
        points_tsv += "\t".join(str(row[key]) for key in point_fields) + "\n"
    atomic_write(args.campaign_root / "summary" / "all_points_aa4.tsv", points_tsv)
    atomic_write(args.campaign_root / "summary" / "all_points.tsv", points_tsv)

    pair_fields = ["seed", "selected_iteration", "checkpoint", "checkpoint_sha256"]
    pair_fields.extend(f"aa{aa}_{metric}" for aa in (0, 4) for metric in RATE_FIELDS)
    paired_tsv = "\t".join(pair_fields) + "\n"
    for row in paired:
        flat: dict[str, object] = {
            "seed": row["seed"],
            "selected_iteration": row["selected_iteration"],
            "checkpoint": row["checkpoint"],
            "checkpoint_sha256": row["checkpoint_sha256"],
        }
        for aa in (0, 4):
            flat.update({f"aa{aa}_{metric}": row[f"aa{aa}"][metric] for metric in RATE_FIELDS})
        paired_tsv += "\t".join(str(flat[key]) for key in pair_fields) + "\n"
    atomic_write(args.campaign_root / "summary" / "selected_checkpoint_aa0_aa4.tsv", paired_tsv)

    aggregate = {
        f"aa{aa}": {
            metric: mean_sd([float(row[f"aa{aa}"][metric]) for row in paired])
            for metric in RATE_FIELDS
        }
        for aa in (0, 4)
    }
    fixed_iterations = {}
    for iteration in ITERS:
        subset = [row for row in aa4_points if row["iteration"] == iteration]
        fixed_iterations[str(iteration)] = {
            metric: mean_sd([float(row[metric]) for row in subset])
            for metric in ("valid", "msun", "sun", "combined")
        }

    expected_path = args.campaign_root / "source_snapshot_v1" / "control" / "expected_results.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8")) if expected_path.is_file() else None
    summary = {
        "schema_version": 2,
        "experiment": "O06 four-seed AA4 selection with matched AA0 strict625 reporting",
        "selection_schedule": "AA4 only",
        "missing": missing,
        "per_seed_selected_checkpoint": paired,
        "selected_checkpoint_aggregate": aggregate,
        "aa4_fixed_iteration_aggregate": fixed_iterations,
        "historical_aa4_reference": expected,
        "interpretation": (
            "AA0 and AA4 are evaluated on the same AA4-selected checkpoint per training seed. "
            "GPU relaxation and RL kernels are not guaranteed bitwise deterministic."
        ),
    }
    atomic_write(
        args.campaign_root / "summary" / "summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )
    atomic_write(
        args.campaign_root / "summary" / "missing.txt",
        "\n".join(missing) + ("\n" if missing else ""),
    )

    lines = [
        "# O06: AA4 selection with matched AA0/AA4 strict-625 reporting",
        "",
        "AA4 selects among it10/20/30/40. AA0 evaluates that same checkpoint without reselection.",
        "",
        "| seed | best iter | AA0 MSUN | AA0 SUN | AA0 Combined | AA4 MSUN | AA4 SUN | AA4 Combined |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in paired:
        aa0 = row["aa0"]
        aa4 = row["aa4"]
        lines.append(
            f"| {row['seed']} | {row['selected_iteration']} | {aa0['msun']:.4f} | "
            f"{aa0['sun']:.4f} | {aa0['combined']:.4f} | {aa4['msun']:.4f} | "
            f"{aa4['sun']:.4f} | {aa4['combined']:.4f} |"
        )
    if paired:
        lines.extend(["", "Four-seed mean ± sample SD:", ""])
        for aa in (0, 4):
            for metric in ("msun", "sun", "combined"):
                stats = aggregate[f"aa{aa}"][metric]
                lines.append(
                    f"- AA{aa} {metric}: {stats['mean']:.4f} ± {stats['sample_sd']:.4f} (n={stats['n']})"
                )
    if missing:
        lines.extend(["", "Incomplete groups: " + ", ".join(missing)])
    atomic_write(args.campaign_root / "summary" / "results.md", "\n".join(lines) + "\n")

    if not missing:
        atomic_write(
            args.campaign_root / "summary" / "CAMPAIGN_COMPLETE",
            "groups=4\naa4_points=16\naa0_matched_points=4\n",
        )
    print(
        f"[aggregate] complete={4-len(missing)}/4 "
        f"aa4_points={len(aa4_points)}/16 aa0_matched={len(paired)}/4"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
