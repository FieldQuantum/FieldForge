#!/usr/bin/env python3
"""Merge sharded CSP eval outputs (`csp_eval_<split>.json`) into one report.

`components/eval_csp.py --index_start/--limit` splits a big test split across
GPUs. Each shard writes its own `csp_eval_<split>.json`. The two metrics merge
with *different* weights, and getting this wrong silently biases the number:

  match_rate : weighted by n_eval          (every question counts once)
  mean_rms   : weighted by matched count   (RMSE is a mean over matched only,
                                            see RecEvalBatch.get_match_rate_and_rms_for_k)

A shard with zero matches has rms=nan and must contribute zero RMSE weight.

Usage:
    .venv/bin/python -m fieldforge.core.scripts.merge_csp_shards outputs/eval_csp/<run>/shard*
    .venv/bin/python -m fieldforge.core.scripts.merge_csp_shards <dir-with-shard-subdirs> --split test
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _matched_count(match_rate: float, n_eval: int) -> int:
    """Recover the integer matched count that produced this match_rate."""
    return int(round(match_rate * n_eval))


def merge_shards(shards: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge shard payloads into a single report dict.

    Raises ValueError on overlapping index ranges, mismatched checkpoints, or
    mismatched topk_list -- all of which mean the shards are not a clean
    partition of one eval and must not be averaged.
    """
    if not shards:
        raise ValueError("no shards to merge")

    ckpts = {s["checkpoint"] for s in shards}
    if len(ckpts) > 1:
        raise ValueError(f"shards disagree on checkpoint: {sorted(ckpts)}")

    topk_sets = {tuple(s["topk_list"]) for s in shards}
    if len(topk_sets) > 1:
        raise ValueError(f"shards disagree on topk_list: {sorted(topk_sets)}")
    topk_list = list(sorted(topk_sets)[0])

    # Reject overlapping / duplicated index ranges.
    spans = sorted((int(s["index_start"]), int(s["n_eval"])) for s in shards)
    for (s0, n0), (s1, _) in zip(spans, spans[1:]):
        if s1 < s0 + n0:
            raise ValueError(
                f"shard index ranges overlap: [{s0}, {s0 + n0}) and starts at {s1}"
            )

    n_eval_total = sum(int(s["n_eval"]) for s in shards)
    n_total = max(int(s["n_total"]) for s in shards)

    metrics: dict[str, float] = {}
    for k in topk_list:
        mr_key, rms_key = f"top{k}_match_rate", f"top{k}_mean_rms"

        matched_total = 0
        rms_weighted_sum = 0.0
        for s in shards:
            n_eval = int(s["n_eval"])
            mr = float(s["metrics"][mr_key])
            matched = _matched_count(mr, n_eval)
            matched_total += matched
            if matched > 0:
                rms = float(s["metrics"][rms_key])
                if math.isfinite(rms):
                    rms_weighted_sum += rms * matched

        metrics[mr_key] = matched_total / n_eval_total if n_eval_total else 0.0
        metrics[rms_key] = (
            rms_weighted_sum / matched_total if matched_total > 0 else float("nan")
        )

    ref = shards[0]
    return {
        "checkpoint": ref["checkpoint"],
        "split": ref["split"],
        "n_total": n_total,
        "n_eval": n_eval_total,
        "coverage_complete": n_eval_total == n_total,
        "n_shards": len(shards),
        "shard_index_starts": [s for s, _ in spans],
        "topk_list": topk_list,
        "sample_seed": ref["sample_seed"],
        "sample_mode": ref["sample_mode"],
        "sampler": ref["sampler"],
        "metrics": metrics,
    }


def _collect_json_paths(inputs: list[str], split: str) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            found = sorted(p.rglob(f"csp_eval_{split}.json"))
            if not found:
                raise SystemExit(f"no csp_eval_{split}.json under {p}")
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    # de-dup while preserving order
    seen, uniq = set(), []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="shard dirs, a parent dir, or csp_eval_*.json paths")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--output", default="", help="write merged JSON here (default: stdout only)")
    args = ap.parse_args()

    paths = _collect_json_paths(args.inputs, args.split)
    shards = [json.loads(p.read_text()) for p in paths]
    print(f"[merge] {len(shards)} shard(s):")
    for p, s in zip(paths, shards):
        print(f"  {p}  n_eval={s['n_eval']} index_start={s['index_start']}")

    merged = merge_shards(shards)

    print("\n===== CSP EVAL (merged) =====")
    print(f"checkpoint:  {merged['checkpoint']}")
    print(f"split:       {merged['split']} ({merged['n_eval']}/{merged['n_total']})")
    if not merged["coverage_complete"]:
        print(
            f"⚠ INCOMPLETE COVERAGE: {merged['n_eval']} of {merged['n_total']} "
            f"questions evaluated -- these numbers are NOT the full-split result."
        )
    aa = merged["sampler"].get("rf_aa_coords", 0.0)
    print(f"sampler:     rf_aa_coords={aa} rf_aa_lattice={merged['sampler'].get('rf_aa_lattice', 0.0)}")
    for k in merged["topk_list"]:
        mr = merged["metrics"][f"top{k}_match_rate"]
        rms = merged["metrics"][f"top{k}_mean_rms"]
        rms_str = "nan" if not math.isfinite(rms) else f"{rms:.6f}"
        print(f"  CSP@{k:<3d}  Match Rate = {mr:.4f}   RMSE = {rms_str}")

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merged, indent=2))
        print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    main()
