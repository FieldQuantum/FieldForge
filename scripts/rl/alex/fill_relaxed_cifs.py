#!/usr/bin/env python3
"""Copy relaxed CIFs from a fill run into a target run until a desired count."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def count_cifs(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for _ in path.glob("*.cif"))


def next_target_path(target_dir: Path) -> Path:
    idx = 0
    while True:
        candidate = target_dir / f"relaxed_{idx:04d}.cif"
        if not candidate.exists():
            return candidate
        idx += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-run", required=True)
    parser.add_argument("--fill-run", required=True)
    parser.add_argument("--fill-seed", default="")
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--desired-count", type=int, required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()

    target_dir = Path(args.target_dir)
    source_dir = Path(args.source_dir)
    manifest = Path(args.manifest)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    have = count_cifs(target_dir)
    if have >= args.desired_count:
        print(f"[fill-copy] target already complete: {have}/{args.desired_count}")
        return 0

    need = args.desired_count - have
    sources = sorted(source_dir.glob("*.cif"))
    if len(sources) < need:
        print(
            f"[fill-copy] insufficient source CIFs: need {need}, have {len(sources)} in {source_dir}",
            flush=True,
        )
        return 2

    write_header = not manifest.exists() or manifest.stat().st_size == 0
    with manifest.open("a", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        if write_header:
            writer.writerow(["target_run", "fill_run", "fill_seed", "source_file", "target_file"])
        for src in sources[:need]:
            dst = next_target_path(target_dir)
            shutil.copy2(src, dst)
            writer.writerow([args.target_run, args.fill_run, args.fill_seed, str(src), str(dst)])

    after = count_cifs(target_dir)
    print(f"[fill-copy] copied {need} CIFs; target now {after}/{args.desired_count}")
    return 0 if after >= args.desired_count else 3


if __name__ == "__main__":
    raise SystemExit(main())
