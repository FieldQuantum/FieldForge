#!/usr/bin/env python3
"""Summarize latest single-seed 625-CIF MACE-only LeMatBench results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
EXPECTED_TOTAL = 625


@dataclass(frozen=True)
class Result:
    label: str
    checkpoint: str
    seed: int
    cif_dir: str
    bench_name: str
    result_json: str
    total: int
    valid_count: int
    valid_rate: float
    stable_count: int
    metastable_count: int
    sun_count: int
    msun_count: int
    sun_valid_rate: float
    msun_valid_rate: float
    sun_total_rate: float
    msun_total_rate: float
    combined_total_rate: float
    mean_ehull_mace: float
    failed_count: int


def repr_number(text: str, name: str, default: float = math.nan) -> float:
    pattern = rf"'{re.escape(name)}':\s*(?:np\.float64\()?({NUMBER})"
    match = re.search(pattern, text)
    return float(match.group(1)) if match else default


def latest_result(results_root: Path, bench_name: str, config: str) -> Path:
    matches = sorted(
        results_root.glob(f"{bench_name}_{config}_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"no result for {bench_name} in {results_root}")
    return matches[0]


def load_result(row: dict[str, str], results_root: Path, config: str) -> Result:
    path = latest_result(results_root, row["bench_name"], config)
    payload = json.loads(path.read_text())
    validity = payload.get("validity_filtering", {})
    total = int(validity.get("total_input_structures", 0))
    valid_count = int(validity.get("valid_structures", 0))
    valid_rate = float(validity.get("validity_rate", math.nan))
    if total != EXPECTED_TOTAL:
        raise ValueError(
            f"{path}: expected {EXPECTED_TOTAL} input structures, found {total}"
        )
    if not 0 <= valid_count <= total:
        raise ValueError(f"{path}: invalid valid_structures={valid_count} for total={total}")
    expected_valid_rate = valid_count / total
    if not math.isfinite(valid_rate) or not math.isclose(
        valid_rate, expected_valid_rate, rel_tol=0.0, abs_tol=1e-8
    ):
        raise ValueError(
            f"{path}: validity_rate={valid_rate} disagrees with "
            f"valid_structures/total={expected_valid_rate}"
        )
    sun_repr = str(payload.get("results", {}).get("sun", ""))
    stability_repr = str(payload.get("results", {}).get("stability", ""))

    stable_count = int(repr_number(sun_repr, "stable_count", 0.0))
    metastable_count = int(repr_number(sun_repr, "metastable_count", 0.0))
    sun_count = int(repr_number(sun_repr, "sun_count", 0.0))
    msun_count = int(repr_number(sun_repr, "msun_count", 0.0))
    failed_count = int(repr_number(sun_repr, "failed_count", 0.0))
    named_counts = {
        "stable_count": stable_count,
        "metastable_count": metastable_count,
        "sun_count": sun_count,
        "msun_count": msun_count,
        "failed_count": failed_count,
    }
    for name, count in named_counts.items():
        if not 0 <= count <= valid_count:
            raise ValueError(f"{path}: invalid {name}={count} for valid_count={valid_count}")
    if sun_count > stable_count or msun_count > metastable_count:
        raise ValueError(f"{path}: SUN/MSUN counts exceed their stability populations")
    if stable_count + metastable_count > valid_count:
        raise ValueError(f"{path}: stable + metastable exceeds valid_count")
    denominator = EXPECTED_TOTAL
    return Result(
        label=row["label"],
        checkpoint=row["checkpoint"],
        seed=int(row["sample_seed"]),
        cif_dir=row["cif_dir"],
        bench_name=row["bench_name"],
        result_json=str(path),
        total=total,
        valid_count=valid_count,
        valid_rate=valid_rate,
        stable_count=stable_count,
        metastable_count=metastable_count,
        sun_count=sun_count,
        msun_count=msun_count,
        sun_valid_rate=repr_number(sun_repr, "sun_rate"),
        msun_valid_rate=repr_number(sun_repr, "msun_rate"),
        sun_total_rate=sun_count / denominator,
        msun_total_rate=msun_count / denominator,
        combined_total_rate=(sun_count + msun_count) / denominator,
        mean_ehull_mace=repr_number(stability_repr, "mean_e_above_hull_mace"),
        failed_count=failed_count,
    )


def fmt(value: float) -> str:
    return f"{value:.8f}" if math.isfinite(value) else "nan"


def write_tsv(path: Path, results: list[Result]) -> None:
    fields = list(Result.__dataclass_fields__)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(fields)
        for result in results:
            values = []
            for field in fields:
                value = getattr(result, field)
                values.append(fmt(value) if isinstance(value, float) else value)
            writer.writerow(values)


def write_markdown(path: Path, results: list[Result]) -> None:
    ranked = sorted(results, key=lambda row: row.msun_total_rate, reverse=True)
    lines = [
        "# Single-seed 625-CIF MACE-only LeMatBench",
        "",
        "All total rates use the full 625-CIF input as denominator. LeMat valid rates are also retained separately.",
        "",
        "| rank | label | seed | valid | stable | metastable | SUN/625 | MSUN/625 | (SUN+MSUN)/625 | mean E-hull MACE |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, result in enumerate(ranked, 1):
        lines.append(
            f"| {rank} | `{result.label}` | {result.seed} | {fmt(result.valid_rate)} | "
            f"{result.stable_count} | {result.metastable_count} | "
            f"{fmt(result.sun_total_rate)} | {fmt(result.msun_total_rate)} | "
            f"{fmt(result.combined_total_rate)} | {fmt(result.mean_ehull_mace)} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--config", default="comprehensive_mace_hull_prerelaxed_cuda")
    parser.add_argument("--output-tsv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--allow-invalid", action="store_true")
    parser.add_argument("--missing-output", type=Path)
    args = parser.parse_args()

    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    results = []
    missing = []
    for row in rows:
        try:
            results.append(load_result(row, args.results_root, args.config))
        except FileNotFoundError as exc:
            if not args.allow_missing:
                raise
            missing.append({**row, "error": str(exc)})
        except (ValueError, UnicodeError) as exc:
            if not args.allow_invalid:
                raise
            missing.append({**row, "error": str(exc)})
    write_tsv(args.output_tsv, results)
    write_markdown(args.output_md, results)
    if args.missing_output:
        args.missing_output.parent.mkdir(parents=True, exist_ok=True)
        with args.missing_output.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[*rows[0].keys(), "error"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(missing)
    print(
        f"[summary] wrote {len(results)} rows to {args.output_md}; "
        f"missing={len(missing)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
