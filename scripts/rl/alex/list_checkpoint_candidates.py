#!/usr/bin/env python3
"""List and integrity-check unique pre-update candidates for clean evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from fieldforge.rl.grpo.grpo_checkpointing import (  # noqa: E402
    ONLINE_CHECKPOINT_REGISTRY,
)
from fieldforge.rl.grpo.grpo_repro import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_output_dir", required=True)
    parser.add_argument(
        "--output",
        "--output_json",
        dest="output_json",
        default="",
        help="optional atomic JSON output; the candidate list is always printed",
    )
    return parser.parse_args()


def atomic_json_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    train_output = Path(args.train_output_dir).resolve()
    registry_path = train_output / "checkpoints" / ONLINE_CHECKPOINT_REGISTRY
    if not registry_path.is_file():
        raise FileNotFoundError(f"online checkpoint registry not found: {registry_path}")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    rows = []
    for entry in registry.get("candidates", []):
        checkpoint_path = Path(entry["checkpoint_path"])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"candidate checkpoint missing: {checkpoint_path}")
        actual_sha = sha256_file(checkpoint_path)
        expected_sha = str(entry["checkpoint_sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"candidate SHA256 mismatch: {checkpoint_path} "
                f"expected={expected_sha} actual={actual_sha}"
            )
        rows.append(
            {
                "policy_iter": int(entry["policy_iter"]),
                "rollout_iter": int(entry["rollout_iter"]),
                "timing": entry["timing"],
                "roles": list(entry["roles"]),
                "raw_smeta": float(entry["raw_smeta"]),
                "ema_smeta": float(entry["ema_smeta"]),
                "meta_rate": float(entry["meta_rate"]),
                "stable_rate": float(entry["stable_rate"]),
                "novelty_proxy_rate": (
                    float(entry["novelty_proxy_rate"])
                    if entry.get("novelty_proxy_rate") is not None else None
                ),
                "uniqueness_proxy_rate": (
                    float(entry["uniqueness_proxy_rate"])
                    if entry.get("uniqueness_proxy_rate") is not None else None
                ),
                "novel_unique_proxy_rate": (
                    float(entry["novel_unique_proxy_rate"])
                    if entry.get("novel_unique_proxy_rate") is not None else None
                ),
                "comp_valid_rate": float(entry["comp_valid_rate"]),
                "valid_ehull": int(entry["valid_ehull"]),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": actual_sha,
            }
        )
    payload = {
        "protocol_ok": True,
        "train_output_dir": str(train_output),
        "registry_path": str(registry_path),
        "metric_semantics": registry.get("selector_state", {}).get(
            "metric_semantics", {}
        ),
        "num_unique_candidates": len(rows),
        "candidates": rows,
    }
    if args.output_json:
        atomic_json_save(payload, Path(args.output_json))
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
