#!/usr/bin/env python3
"""Read metrics.json files produced by eval and print a comparison table of key metrics.

Implementation of the `fieldforge table` subcommand (entry point in core/_cli.py).

Usage:
    fieldforge table path/to/metrics.json [more.json ...]
    fieldforge table outputs/eval_dng/**/metrics.json
    fieldforge table outputs/eval_dng/<run>                      # auto-discovers metrics.json in subdirs

Optional output formats:
    --format {plain,markdown,csv}   default plain
    --output FILE                   write to a file instead of stdout
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# column name -> how the value is obtained:
#   list[str]  = keys looked up in metrics.json with priority fallback
#   callable   = derived column; takes the metrics dict and returns a number (None = missing data)
#                note: pick / derive_* referenced in the lambda bodies are defined below and are
#                only resolved by name at call time.
COLUMNS: list[tuple[str, object]] = [
    ("Struct. Val.", ["struct_valid_rate"]),
    ("Comp. Val.",   ["comp_valid_rate"]),
    ("Valid",        ["valid_rate"]),
    ("Unique",       ["unique_rate"]),
    ("Novel",        ["novel_rate"]),
    ("U.N.",         ["un_rate"]),
    ("Stable",       ["eval/thermo_stable_rate", "eval/nequip_stability/stability"]),
    ("S.U.N.",       ["SUN"]),
    ("metastable",   ["eval/thermo_metastable_rate", "eval/nequip_stability/metastability"]),
    ("MSUN",         ["MSUN"]),
    ("MSUN+SUN",     lambda m: derive_msun_plus_sun(m)),
    ("wdist-ρ",      ["sample_dist/wdist_density_mass", "sample_dist/wdist_density_atomic"]),
    ("wdist N-ary",  ["sample_dist/wdist_nary"]),
    ("E Above Hull", ["eval/thermo_e_above_hull_mean", "eval/nequip_stability/e_above_hull_mean"]),
]


def load_metrics(path: Path) -> dict:
    # Standard JSON does not allow Infinity, but Infinity literals do occur in real files;
    # Python's json parses them by default (NaN/Infinity are a non-standard extension, on by default).
    with path.open("r") as f:
        return json.load(f)


def pick(metrics: dict, keys: list[str]):
    for k in keys:
        if k in metrics:
            v = metrics[k]
            if v is None:
                continue
            try:
                if isinstance(v, float) and math.isnan(v):
                    continue
            except TypeError:
                pass
            return v
    return None


def derive_msun_plus_sun(metrics: dict):
    """Sum of MSUN + SUN.

    ⚠ Metric-definition reminder: the metastable criterion is e_above_hull <= 0.1 and stable is
    <= 0.0, so SUN ⊂ MSUN — this sum counts stable∧U∧N structures twice, i.e. it is a composite
    score that "gives strictly stable structures 2× weight", not a mutually exclusive decomposition.
    For mutually exclusive quantities, subtract the MSUN and (MSUN - SUN) columns yourself.
    """
    msun = pick(metrics, ["MSUN"])
    sun = pick(metrics, ["SUN"])
    if msun is None or sun is None:
        return None
    try:
        return float(msun) + float(sun)
    except (TypeError, ValueError):
        return None


def fmt(value, ndigits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return str(value)
        return f"{value:.{ndigits}f}"
    return str(value)


def short_name(path: Path) -> str:
    """Pick an informative short name: parent directory / file name."""
    if path.name == "metrics.json":
        # use the two directory levels above
        parts = path.parts
        if len(parts) >= 3:
            return "/".join(parts[-3:-1])
        return path.parent.name
    return path.stem


def expand_inputs(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            found = sorted(p.rglob("metrics.json"))
            if not found:
                print(f"[warn] directory {p} contains no metrics.json", file=sys.stderr)
            paths.extend(found)
        elif p.exists():
            paths.append(p)
        else:
            print(f"[warn] path does not exist: {p}", file=sys.stderr)
    return paths


def render_plain(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "  "
    lines = [sep.join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append(sep.join("-" * w for w in widths))
    for r in rows:
        lines.append(sep.join(c.ljust(w) for c, w in zip(r, widths)))
    return "\n".join(lines)


def render_markdown(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def render_csv(headers: list[str], rows: list[list[str]]) -> str:
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers)
    w.writerows(rows)
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="metrics.json file(s) or directories containing them")
    ap.add_argument("--format", choices=["plain", "markdown", "csv"], default="plain")
    ap.add_argument("--output", "-o", help="write to a file (default stdout)")
    ap.add_argument("--ndigits", type=int, default=4, help="number of decimal places for floats (default 4)")
    ap.add_argument("--name-from", choices=["parent", "run_name", "full"], default="parent",
                    help="row name source: parent directory / meta.run_name / full path")
    args = ap.parse_args(argv)

    files = expand_inputs(args.paths)
    if not files:
        print("no usable metrics.json found", file=sys.stderr)
        return 1

    headers = ["Run"] + [c[0] for c, _ in [(c, k) for c, k in COLUMNS]]
    headers = ["Run"] + [name for name, _ in COLUMNS]
    rows: list[list[str]] = []
    for fp in files:
        try:
            data = load_metrics(fp)
        except Exception as e:
            print(f"[warn] failed to read {fp}: {e}", file=sys.stderr)
            continue
        metrics = data.get("metrics", data)
        meta = data.get("meta", {})
        if args.name_from == "run_name" and meta.get("run_name"):
            name = meta["run_name"]
        elif args.name_from == "full":
            name = str(fp)
        else:
            name = short_name(fp)

        row = [name]
        for _, spec in COLUMNS:
            value = spec(metrics) if callable(spec) else pick(metrics, spec)
            row.append(fmt(value, args.ndigits))
        rows.append(row)

    if args.format == "markdown":
        out = render_markdown(headers, rows)
    elif args.format == "csv":
        out = render_csv(headers, rows)
    else:
        out = render_plain(headers, rows)

    if args.output:
        Path(args.output).write_text(out + ("\n" if not out.endswith("\n") else ""))
    else:
        print(out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
