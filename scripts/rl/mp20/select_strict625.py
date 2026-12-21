#!/usr/bin/env python3
"""Select one strict-625 checkpoint using a preregistered ranking."""

from __future__ import annotations

import argparse
import hashlib
import json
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
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, Path]:
    checkpoints: dict[str, Path] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if fields[0] == "label":
            continue
        if len(fields) < 2:
            raise ValueError(f"malformed manifest line: {line}")
        label, checkpoint = fields[:2]
        if label in checkpoints:
            raise ValueError(f"duplicate label in manifest: {label}")
        checkpoints[label] = Path(checkpoint).resolve()
    return checkpoints


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--iters", default="10,20,30,40")
    parser.add_argument("--aa-coords", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    allowed_iters = [int(item) for item in args.iters.split(",") if item]
    if allowed_iters != [10, 20, 30, 40]:
        parser.error("this campaign is preregistered for it10,20,30,40")
    validation = json.loads(args.validation.read_text(encoding="utf-8"))
    candidates = validation.get("candidates", {})
    manifest = load_manifest(args.manifest)

    rows: list[dict[str, object]] = []
    for iteration in allowed_iters:
        label = f"{args.prefix}_it{iteration:03d}"
        if label not in candidates or label not in manifest:
            raise SystemExit(f"missing validated candidate: {label}")
        checkpoint = manifest[label]
        if not checkpoint.is_file():
            raise SystemExit(f"missing checkpoint: {checkpoint}")
        metrics = candidates[label]
        total = int(metrics["total"])
        if total != 625:
            raise SystemExit(f"{label}: expected total=625, found {total}")
        rows.append(
            {
                "label": label,
                "iteration": iteration,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256(checkpoint),
                "total": total,
                "valid": int(metrics["valid"]),
                "stable": int(metrics["stable"]),
                "metastable_inclusive": int(metrics["metastable_inclusive"]),
                "sun_count": int(metrics["sun_count"]),
                "msun_count": int(metrics["msun_count"]),
                "combined_count": int(metrics["sun_count"]) + int(metrics["msun_count"]),
                "mean_ehull_mace": float(metrics["mean_ehull_mace"]),
            }
        )

    # Primary: Combined. Tie breakers: MSUN, Valid, then earlier iteration.
    winner = max(
        rows,
        key=lambda row: (
            row["combined_count"],
            row["msun_count"],
            row["valid"],
            -row["iteration"],
        ),
    )
    payload = {
        "schema_version": 1,
        "selection_protocol": {
            "benchmark": "strict625",
            "sample_seed": 21793,
            "aa_coords": args.aa_coords,
            "aa_lattice": 0,
            "primary": "MSUN + SUN",
            "tie_breakers": ["MSUN", "Valid", "earlier iteration"],
        },
        "eligible_iterations": allowed_iters,
        "winner": winner,
        "candidates": rows,
    }
    atomic_write(args.output_dir / "selection.json", json.dumps(payload, indent=2, sort_keys=True) + "\n")
    atomic_write(
        args.output_dir / "selected.env",
        "".join(
            (
                f"SELECTED_LABEL={winner['label']}\n",
                f"SELECTED_ITER={winner['iteration']}\n",
                f"SELECTED_CHECKPOINT={winner['checkpoint']}\n",
                f"SELECTED_CHECKPOINT_SHA256={winner['checkpoint_sha256']}\n",
                f"SELECTED_VALID={winner['valid']}\n",
                f"SELECTED_SUN={winner['sun_count']}\n",
                f"SELECTED_MSUN={winner['msun_count']}\n",
                f"SELECTED_COMBINED={winner['combined_count']}\n",
            )
        ),
    )
    print(
        f"[selected] iter={winner['iteration']} combined={winner['combined_count']}/625 "
        f"msun={winner['msun_count']} sun={winner['sun_count']} valid={winner['valid']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
