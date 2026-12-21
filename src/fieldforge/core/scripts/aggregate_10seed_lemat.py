#!/usr/bin/env python
"""Aggregate an N-seed LeMat evaluation: per-sample metrics mean±std + full-pool un_rate
+ intersection-definition MSUN/SUN + merged relaxed CIFs.

Companion to `fieldforge eval -c configs/eval/lematbench.yaml`: the latter runs N seeds from its
seeds list, each written by eval_dng.py to ``<report_dir>/seed_<K>/``, producing metrics.json /
samples.pt / per_struct_ehull.json / relaxed_samples/*.cif.

Metric-definition essentials (see README section 2 "Evaluation", the LeMat-Bench submission
structure part, and section 4 "Metric definitions and key conventions"; do not change):
  - Per-sample metrics (valid/comp_valid/struct_valid/novel/metastable) are unbiased per sample →
    slice by seed to get N numbers → mean±std (this is the cheap error bar; the mean is as precise
    as one large-batch run).
  - uniqueness is pairwise in-pool deduplication, and the smaller the batch the more optimistic
    it is → ``un_rate`` must be recomputed once on the merged full pool (N×1000), which is
    equivalent to the current single-seed large-batch definition. The per-seed unique_rate is for
    reference only and must not be taken directly as an estimate for N×1000.
  - MSUN/SUN have exactly one definition: relaxed_pool_intersection (see pool_intersection()).
  - Selection is purely random (the first 250/seed of the generation pool), without any
    critic/energy-based filtering.

Usage:
  .venv/bin/python -m fieldforge.core.scripts.aggregate_10seed_lemat \
    --report_dir outputs/eval_dng/<run>_lemat_10seed \
    [--data_root data/mp20] [--out_cif_dir <report_dir>/lemat_2500] [--no-novelty]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from statistics import mean, stdev

import torch

# Per-sample (batch-independent) metrics → mean±std over the N batches. unique_rate is listed
# for reference only (optimistic within a batch).
PER_SAMPLE_KEYS = [
    "valid_rate",
    "comp_valid_rate",
    "struct_valid_rate",
    "novel_rate",
    "unique_rate",
    "eval/thermo_metastable_rate",
]
METASTABLE_KEY = "eval/thermo_metastable_rate"


# ----------------------------- Pure statistics functions (unit-testable) -----------------------------
def _is_num(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and not math.isnan(float(v))


def summarize(values) -> dict:
    """One metric over N seeds → mean / sample std (ddof=1) / standard error SE / n / min / max."""
    vals = [float(v) for v in values if _is_num(v)]
    if not vals:
        return {"mean": float("nan"), "std": 0.0, "se": float("nan"), "n": 0,
                "min": float("nan"), "max": float("nan")}
    m = mean(vals)
    s = stdev(vals) if len(vals) >= 2 else 0.0
    se = s / math.sqrt(len(vals)) if len(vals) >= 1 else float("nan")
    return {"mean": m, "std": s, "se": se, "n": len(vals),
            "min": min(vals), "max": max(vals)}


def pool_metastable(records) -> dict:
    """Merge N sets of per_struct_ehull records → full-pool metastable_rate (= current definition).

    Consistent with stability.py: the denominator is the number of successful relaxations
    (status==ok), the numerator is the number with e_hull<=0.1.
    """
    ok = [r for r in records if r.get("status") == "ok"]
    n_ok = len(ok)
    n_meta = sum(1 for r in ok if r.get("metastable"))
    n_stable = sum(1 for r in ok if r.get("stable"))
    rate = (n_meta / n_ok) if n_ok else float("nan")
    stable_rate = (n_stable / n_ok) if n_ok else float("nan")
    return {"metastable_rate": rate, "stable_rate": stable_rate,
            "n_ok": n_ok, "n_metastable": n_meta, "n_stable": n_stable,
            "n_records": len(records)}


def pool_intersection(seed_dirs) -> dict:
    """The current, sole definition relaxed_pool_intersection: recompute U/N on the **relaxation
    pool itself** and take the true intersection.

    ⚠ Never estimate MSUN/SUN by "multiplying marginal rates" (metastable_rate × un_rate): the two
      factors come from **different pools** (metastable from the THERMO_COUNT relaxed structures,
      un_rate from the NUM_SAMPLES full generation pool), so the product is undefined; it also
      assumes stability is independent of U∧N, whereas empirically they are negatively correlated
      (the more stable, the more likely it already exists in MP), inflating the result by about
      0.05 in practice. This function is the only valid MSUN/SUN.

    Alignment basis: relaxed_samples/relaxed_%04d.cif ↔ per_struct_ehull[i]
    (composition and atom count agree record by record, verified).
    """
    from pymatgen.core import Structure
    from fieldforge.core.datasets.mp20_tokens import MP20Tokens
    from fieldforge.core.metrics.uniqueness_novelty import compute_uniqueness_novelty
    from fieldforge.core.datasets.statistics import dataset_to_structures

    structs, meta_flags, stable_flags = [], [], []
    for sd in seed_dirs:
        eh = sd / "per_struct_ehull.json"
        cifs = sorted((sd / "relaxed_samples").glob("*.cif"))
        if not eh.exists() or not cifs:
            continue
        recs = json.loads(eh.read_text())
        if len(cifs) != len(recs):
            print(f"  !! {sd.name}: CIF {len(cifs)} != ehull {len(recs)}, skipping this seed")
            continue
        for c, r in zip(cifs, recs):
            try:
                structs.append(Structure.from_file(str(c)))
            except Exception:
                continue                      # unreadable: not counted in U/N, still in the denominator
            meta_flags.append(bool(r.get("metastable")))
            stable_flags.append(bool(r.get("stable")))

    n = len(structs)
    if n == 0:
        return {}
    # 🚨 The novelty reference set must follow the run's training dataset: evaluating an Alexandria
    #    model against MP-20 would misjudge many structures already in Alexandria as novel. Read it
    #    from the meta of the seed metrics.
    data_root, nmax = "data/mp20", 20
    for sd in seed_dirs:
        mj = sd / "metrics.json"
        if mj.exists():
            meta = json.loads(mj.read_text()).get("meta", {})
            data_root = meta.get("data_root", data_root)
            nmax = int(meta.get("nmax", nmax))
            break
    print(f"  [intersection] novelty reference set: {data_root} (nmax={nmax})", flush=True)
    split = "train" if (Path(data_root) / "raw" / "train.csv").exists() else "all"
    ds = MP20Tokens(root=data_root, augment_translate=False, split=split, nmax=nmax)
    un = compute_uniqueness_novelty(structs, dataset_to_structures(ds), minimum_nary=1)
    iu, inv = un["is_unique"], un["is_novel"]
    m = min(len(iu), len(inv), len(meta_flags))
    n_msun = sum(1 for i in range(m) if meta_flags[i] and iu[i] and inv[i])
    n_sun = sum(1 for i in range(m) if stable_flags[i] and iu[i] and inv[i])
    return {
        "sun_definition": "relaxed_pool_intersection",
        "novelty_ref": data_root,
        "n_pool": n,
        "MSUN": n_msun / n, "SUN": n_sun / n,
        "n_metastable_and_un": n_msun, "n_stable_and_un": n_sun,
        "pool_unique_rate": un["unique_rate"], "pool_novel_rate": un["novel_rate"],
        "pool_un_rate": un["un_rate"],
        "metastable_rate": sum(meta_flags) / n, "stable_rate": sum(stable_flags) / n,
    }


# ----------------------------- IO / main flow -----------------------------
def _find_seed_dirs(report_dir: Path) -> list[Path]:
    dirs = sorted(d for d in report_dir.glob("seed_*") if (d / "metrics.json").exists())
    return dirs


def _load_metrics(seed_dir: Path) -> dict:
    return json.loads((seed_dir / "metrics.json").read_text())


def _pool_un_rate(seed_dirs: list[Path], data_root: str, nmax: int) -> dict:
    """Merge samples.pt of all seeds and recompute uniqueness/novelty on the full pool
    (minimum_nary=1, the same definition as eval)."""
    from fieldforge.core.datasets.mp20_tokens import MP20Tokens
    from fieldforge.core.metrics.dng import compute_novelty_metrics
    from fieldforge.core.datasets.statistics import dataset_to_structures

    merged: list = []
    for d in seed_dirs:
        pt = d / "samples.pt"
        if pt.exists():
            merged.extend(torch.load(pt, map_location="cpu", weights_only=False))
    if not merged:
        return {"unique_rate": float("nan"), "novel_rate": float("nan"),
                "un_rate": float("nan"), "n_pool": 0}

    train_split = "train" if (Path(data_root) / "raw" / "train.csv").exists() else "all"
    ds = MP20Tokens(root=data_root, augment_translate=False, split=train_split, nmax=nmax)
    ref = dataset_to_structures(ds)
    res = compute_novelty_metrics(merged, ref, limit=len(merged), minimum_nary=1)
    return {"unique_rate": res.unique_rate, "novel_rate": res.novel_rate,
            "un_rate": res.un_rate, "n_pool": len(merged)}


def _merge_relaxed_cifs(seed_dirs: list[Path], out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in seed_dirs:
        rdir = d / "relaxed_samples"
        if not rdir.exists():
            continue
        for cif in sorted(rdir.glob("*.cif")):
            shutil.copy(cif, out_dir / f"{d.name}_{cif.name}")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report_dir", required=True,
                    help="Directory containing the seed_*/ subdirectories "
                         "(the report_dir of fieldforge eval -c configs/eval/lematbench.yaml).")
    ap.add_argument("--data_root", default=None,
                    help="Training-set root (used for full-pool novelty); by default read from "
                         "the metrics.json meta of one seed.")
    ap.add_argument("--out_cif_dir", default=None,
                    help="Target directory for the merged relaxed CIFs; "
                         "defaults to <report_dir>/lemat_pool.")
    ap.add_argument("--no-novelty", dest="novelty", action="store_false",
                    help="Skip the full-pool novelty recomputation (when samples.pt is absent).")
    args = ap.parse_args()

    report_dir = Path(args.report_dir)
    seed_dirs = _find_seed_dirs(report_dir)
    if not seed_dirs:
        raise SystemExit(f"[aggregate] no seed_* subdirectory containing metrics.json under {report_dir}.")
    print(f"[aggregate] found {len(seed_dirs)} seed directories: {[d.name for d in seed_dirs]}")

    # 1) per-sample metrics mean±std
    per_seed_metrics = [_load_metrics(d)["metrics"] for d in seed_dirs]
    per_sample_summary: dict[str, dict] = {}
    for key in PER_SAMPLE_KEYS:
        per_sample_summary[key] = summarize([m.get(key) for m in per_seed_metrics])

    # 2) full-pool metastable (merged per_struct_ehull)
    pool_meta = {"metastable_rate": float("nan"), "n_ok": 0}
    all_records: list = []
    for d in seed_dirs:
        pj = d / "per_struct_ehull.json"
        if pj.exists():
            all_records.extend(json.loads(pj.read_text()))
    if all_records:
        pool_meta = pool_metastable(all_records)

    # 3) full-pool un_rate
    meta0 = _load_metrics(seed_dirs[0]).get("meta", {})
    data_root = args.data_root or meta0.get("data_root", "data/mp20")
    nmax = int(meta0.get("nmax", 20))
    pool_nov = {"un_rate": float("nan"), "unique_rate": float("nan"),
                "novel_rate": float("nan"), "n_pool": 0}
    if args.novelty:
        print("[aggregate] recomputing uniqueness/novelty on the merged full pool …")
        pool_nov = _pool_un_rate(seed_dirs, data_root, nmax)

    # 4) merge relaxed CIFs → LeMat submission set
    out_cif_dir = Path(args.out_cif_dir) if args.out_cif_dir else (report_dir / "lemat_pool")
    n_cif = _merge_relaxed_cifs(seed_dirs, out_cif_dir)

    # 5) intersection definition (the only valid MSUN/SUN)
    print("\n[aggregate] recomputing U/N on the relaxation pool → intersection MSUN/SUN …", flush=True)
    inter = pool_intersection(seed_dirs)

    report = {
        "report_dir": str(report_dir),
        "seeds": [d.name for d in seed_dirs],
        "per_sample_summary": per_sample_summary,
        "pool_metastable": pool_meta,
        "pool_novelty": pool_nov,
        "intersection": inter,
        "lemat_cif": {"dir": str(out_cif_dir), "n": n_cif},
    }
    (report_dir / "aggregate.json").write_text(json.dumps(report, indent=2))

    # print
    print("\n================ Per-sample metrics (N-seed mean ± std, parentheses = SE of the mean) "
          "================")
    for key in PER_SAMPLE_KEYS:
        s = per_sample_summary[key]
        tag = " [optimistic within a batch, reference only]" if key == "unique_rate" else ""
        print(f"  {key:34s} {s['mean']:.4f} ± {s['std']:.4f}  (SE {s['se']:.4f}, n={s['n']})" + tag)
    print("\n================ Full-pool definition (= current single-seed large batch) ================")
    print(f"  pool unique_rate   {pool_nov['unique_rate']}")
    print(f"  pool novel_rate    {pool_nov['novel_rate']}")
    print(f"  pool un_rate       {pool_nov['un_rate']}  (n_pool={pool_nov['n_pool']})")
    print(f"  pool metastable    {pool_meta['metastable_rate']}  (n_ok={pool_meta['n_ok']})")
    if inter:
        print("\n================ Intersection definition relaxed_pool_intersection (the only valid one) "
              "================")
        print(f"  MSUN               {inter['MSUN']:.4f}   ({inter['n_metastable_and_un']}/{inter['n_pool']})")
        print(f"  SUN                {inter['SUN']:.4f}   ({inter['n_stable_and_un']}/{inter['n_pool']})")
        print(f"  relaxed pool unique {inter['pool_unique_rate']:.4f}  novel {inter['pool_novel_rate']:.4f}  "
              f"un {inter['pool_un_rate']:.4f}  metastable {inter['metastable_rate']:.4f}")
    print(f"\n[aggregate] LeMat submission CIFs: {n_cif} files → {out_cif_dir}")
    print(f"[aggregate] wrote: {report_dir / 'aggregate.json'}")


if __name__ == "__main__":
    main()
