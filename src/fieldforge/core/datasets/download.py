#!/usr/bin/env python3
"""Fetch datasets from their **original public sources**, without any third-party repackaged mirrors.

Each dataset points directly at the repository published by the paper's authors:

  mp20       chaitjo/MP20_ADiT (HF)      -> raw/all.csv, then split locally into
                                             train/val/test by split_mp20.py
  mpts_52    jiaor17/DiffCSP (GitHub)    -> raw/{train,val,test}.csv, usable as-is
  alex_mp20  OMatG/Alex-MP-20 (HF)       -> parquet, converted to CSV locally (see below)

Copyright of the underlying data belongs to the respective projects (see NOTICE); this file only
retrieves it and does not redistribute.

Apart from `cif`, the alex_mp20 parquet columns map one-to-one onto the CSV columns this pipeline
needs; `cif` is rebuilt with pymatgen from `cell` + `positions` (Cartesian, Å) + `atomic_numbers`.
After conversion it matches the existing reference row by row (train 540162 / val 67521 /
test 67521; the material_id sets and row order are identical). The conversion needs pyarrow to
read parquet; if it is missing, a clear message is given instead of a traceback.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

VALID_DATASETS = {"mp20", "mpts_52", "alex_mp20"}

# mp20: ADiT only publishes the merged all.csv; the split is done locally by split_mp20.py
# (contiguous strategy + train_len=27138/val_len=9046, reproducing the standard split row by row).
MP20_HF_REPO = "chaitjo/MP20_ADiT"
MP20_HF_FILE = "raw/all.csv"

# mpts_52: the DiffCSP repo provides the three pre-split CSVs directly; column names match
# this pipeline's (material_id / theoretical / energy_above_hull / formation_energy_per_atom
#   / year / cif).
MPTS52_BASE = "https://raw.githubusercontent.com/jiaor17/DiffCSP/main/data/mpts_52"
MPTS52_FILES = ("train.csv", "val.csv", "test.csv")

ALEX_MP20_HF_REPO = "OMatG/Alex-MP-20"
ALEX_MP20_SPLITS = ("train", "val", "test")
# Target column order matches the existing reference CSV so rows can be diffed one by one.
ALEX_MP20_COLUMNS = (
    "cif", "material_id", "space_group", "chemical_system", "energy_above_hull",
    "dft_band_gap", "dft_bulk_modulus", "dft_mag_density", "hhi_score",
    "ml_bulk_modulus",
)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download datasets from their original public sources "
        "(no third-party repackaged mirrors)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(VALID_DATASETS) + ["all"],
        default=["all"],
        help="Which datasets to download, e.g. --datasets mp20 mpts_52.",
    )
    parser.add_argument("--out", type=Path, default=Path("./data"), help="Local output directory.")
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="mp20: only fetch all.csv, do not split automatically (run split_mp20 manually later).",
    )
    parser.add_argument(
        "--list", dest="list_only", action="store_true", help="List available datasets and exit."
    )
    return parser.parse_args(argv)


def resolve_datasets(selected: list[str] | None) -> list[str]:
    if not selected or "all" in selected:
        return sorted(VALID_DATASETS)
    unknown = sorted(set(selected) - VALID_DATASETS)
    if unknown:
        raise ValueError(f"Unknown dataset(s): {', '.join(unknown)}")
    return sorted(set(selected))


def _fetch_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)  # atomic replace: an interruption never leaves a partial file posing as complete data


def download_mp20(out_dir: Path, *, do_split: bool = True) -> Path:
    """Fetch ADiT's all.csv; by default, then split it locally into train/val/test."""
    from huggingface_hub import hf_hub_download

    root = out_dir / "mp20"
    all_csv = root / "raw" / "all.csv"
    if not all_csv.exists():
        print(f"  fetching from {MP20_HF_REPO}: {MP20_HF_FILE} ...")
        hf_hub_download(
            repo_id=MP20_HF_REPO,
            filename=MP20_HF_FILE,
            repo_type="dataset",
            local_dir=str(root),
        )
    else:
        print("  raw/all.csv already exists, skipping download")

    if do_split:
        from fieldforge.core.datasets.split_mp20 import auto_split_if_missing

        wrote = auto_split_if_missing(str(root))
        print("  split complete" if wrote else "  split files already exist, skipping")
    return root


def download_mpts_52(out_dir: Path) -> Path:
    """Fetch the three pre-split CSVs from the DiffCSP repo."""
    root = out_dir / "mpts_52"
    for name in MPTS52_FILES:
        dest = root / "raw" / name
        if dest.exists():
            print(f"  raw/{name} already exists, skipping")
            continue
        print(f"  fetching {name} from DiffCSP ...")
        _fetch_url(f"{MPTS52_BASE}/{name}", dest)
    return root


def _alex_to_cif(cell, positions, atomic_numbers) -> str:
    """Rebuild a CIF from cell (3x3) + positions (Cartesian, Å) + atomic_numbers."""
    import numpy as np
    from pymatgen.core import Lattice, Structure

    lattice = Lattice(np.asarray([np.asarray(v, dtype=float) for v in cell]))
    coords = np.asarray([np.asarray(v, dtype=float) for v in positions])
    species = [int(z) for z in atomic_numbers]
    struct = Structure(lattice, species, coords, coords_are_cartesian=True)
    return struct.to(fmt="cif")


def download_alex_mp20(out_dir: Path) -> Path:
    """Fetch OMatG's parquet, rebuild cif row by row, and write the CSV this pipeline needs."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:  # pandas.read_parquet's error does not say which dependency is missing
        raise RuntimeError(
            "alex_mp20 needs pyarrow to read parquet. Install it and retry: uv pip install pyarrow"
        ) from exc

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    root = out_dir / "alex_mp20"
    for split in ALEX_MP20_SPLITS:
        dest = root / "raw" / f"{split}.csv"
        if dest.exists():
            print(f"  raw/{split}.csv already exists, skipping")
            continue
        print(f"  fetching from {ALEX_MP20_HF_REPO}: {split}.parquet ...")
        pq = hf_hub_download(
            repo_id=ALEX_MP20_HF_REPO,
            filename=f"{split}.parquet",
            repo_type="dataset",
        )
        df = pd.read_parquet(pq)
        print(f"    rebuilding {len(df)} cif entries ...")
        df["cif"] = [
            _alex_to_cif(c, p_, z)
            for c, p_, z in tqdm(
                zip(df["cell"], df["positions"], df["atomic_numbers"]),
                total=len(df), desc=f"    {split}", unit="struct",
            )
        ]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".csv.part")
        df[list(ALEX_MP20_COLUMNS)].to_csv(tmp, index=False)
        tmp.replace(dest)  # atomic replace: an interruption never leaves a partial file
    return root

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_only:
        print("Available datasets:")
        for name in sorted(VALID_DATASETS):
            print(f"  - {name}")
        return 0

    try:
        selected = resolve_datasets(args.datasets)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {args.out.resolve()}")
    print(f"Selected: {', '.join(selected)}\n")

    failed = []
    for name in selected:
        print(f"[{name}]")
        try:
            if name == "mp20":
                path = download_mp20(args.out, do_split=not args.no_split)
            elif name == "mpts_52":
                path = download_mpts_52(args.out)
            else:  # alex_mp20
                path = download_alex_mp20(args.out)
            print(f"  done -> {path}\n")
        except Exception as exc:  # noqa: BLE001 - one dataset failing must not abort the rest
            failed.append(name)
            print(f"  failed: {exc}\n", file=sys.stderr)

    if failed:
        print(f"The following datasets failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
