#!/usr/bin/env python3
"""Build a deterministic exact-size CIF set from a larger relaxed pool."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def build_subset(
    source: Path, destination: Path, count: int, seed: int
) -> list[tuple[Path, Path]]:
    files = sorted(source.glob("*.cif"))
    if len(files) < count:
        raise ValueError(f"only {len(files)} CIFs in {source}; need {count}")
    selected = files if len(files) == count else sorted(random.Random(seed).sample(files, count))

    destination.mkdir(parents=True, exist_ok=True)
    for old in destination.glob("*.cif"):
        old.unlink()
    copied: list[tuple[Path, Path]] = []
    for index, src in enumerate(selected):
        dst = destination / f"sample_{index:04d}.cif"
        shutil.copy2(src, dst)
        copied.append((src, dst))
    return copied


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--count", type=int, default=625)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be positive")

    try:
        copied = build_subset(args.source, args.destination, args.count, args.seed)
    except ValueError as exc:
        raise SystemExit(f"[error] {exc}") from exc

    selected_sources = [
        {
            "file": dst.name,
            "source": str(src.resolve()),
            "size_bytes": dst.stat().st_size,
        }
        for src, dst in copied
    ]
    payload = {
        "source": str(args.source.resolve()),
        "destination": str(args.destination.resolve()),
        "count": len(copied),
        "selection_seed": args.seed,
        "files": selected_sources,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[cif-subset] wrote {len(copied)} CIFs to {args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
