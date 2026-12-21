#!/usr/bin/env python3
"""Build SFT subsets for MP-20-style CSV files.

Ported from an internal MP-20 SFT subset builder (not shipped with this repo).
Selection logic is carried over unchanged; FieldForge adds
(a) the `spacegroup.number` column alias used by `fieldforge download mp20`, and
(b) `--dataset-root`, which materializes the selection as a training dataset
directory (`<root>/raw/{train,val,test}.csv`) ready for `configs/train/sft_dng.yaml`.

FieldForge usage (the recipe behind sft_dng.yaml: 5000 lowest-E_hull rows):

    python -m fieldforge.core.datasets.build_sft_subset \
        --input data/mp20/raw/train.csv --mode low_hull --target-size 5000 \
        --output data/mp20_sft_lowhull/selection.csv --dataset-root data/mp20_sft_lowhull

    # equal-size random control
    python -m fieldforge.core.datasets.build_sft_subset \
        --input data/mp20/raw/train.csv --mode random --target-size 5000 --seed 42 \
        --output data/mp20_sft_random/selection.csv --dataset-root data/mp20_sft_random

`--dataset-root` writes train.csv with the *original* column set (rows pulled
back from --input by material_id, in --input order) and copies val.csv/test.csv
from the directory --input lives in, so only the training distribution changes.

This script is tailored to the CSV/CIF format shown in the uploaded MP-20 sample:
  material_id, formation_energy_per_atom, pretty_formula, e_above_hull,
  elements, cif, spacegroup_number, ...

It intentionally uses `spacegroup_number` from the CSV rather than the symmetry
fields embedded in the CIF text, because the provided MP-20 CIF strings are
written in P1 even when the original structure has higher symmetry.

Supported selection modes:
  random    - random subset control
  on_hull   - E_hull ~= 0 subset
  low_hull  - E_hull <= threshold subset
  qb        - quality-balanced SFT subset:
              soft low-E_hull weighting + composition/size/symmetry quotas +
              element-distribution correction + structural FPS.
              With --on-hull-fraction F the final subset is split explicitly into
              ~F*target exactly-on-hull rows and ~(1-F)*target near-hull rows
              (0 < E_hull <= --low-hull-threshold); the balancing + element
              correction + FPS pipeline runs independently inside each pool.

Dependencies: numpy, pandas
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


EPS = 1e-12


# ----------------------------- CIF parsing ---------------------------------

def _read_scalar(cif: str, key: str) -> float:
    m = re.search(rf"^{re.escape(key)}\s+([^\s]+)", cif, flags=re.MULTILINE)
    if not m:
        return float("nan")
    token = m.group(1).strip().strip("'\"")
    # Remove CIF uncertainty notation, e.g. 5.431(2)
    token = re.sub(r"\([^)]*\)$", "", token)
    try:
        return float(token)
    except ValueError:
        return float("nan")


def _parse_atom_loop(cif: str) -> Tuple[List[str], np.ndarray]:
    """Parse atom symbols and fractional coordinates from an MP-20 CIF string."""
    lines = [line.rstrip() for line in cif.splitlines()]
    header_idx = None
    for i, line in enumerate(lines):
        if line.strip() == "_atom_site_fract_x":
            header_idx = i
            break
    if header_idx is None:
        return [], np.zeros((0, 3), dtype=float)

    # Find the beginning of the loop.
    loop_start = header_idx
    while loop_start >= 0 and lines[loop_start].strip() != "loop_":
        loop_start -= 1
    if loop_start < 0:
        return [], np.zeros((0, 3), dtype=float)

    headers: List[str] = []
    data_start = loop_start + 1
    while data_start < len(lines) and lines[data_start].lstrip().startswith("_"):
        headers.append(lines[data_start].strip())
        data_start += 1

    required = [
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
    ]
    if not all(h in headers for h in required):
        return [], np.zeros((0, 3), dtype=float)

    idx_symbol = headers.index("_atom_site_type_symbol")
    idx_x = headers.index("_atom_site_fract_x")
    idx_y = headers.index("_atom_site_fract_y")
    idx_z = headers.index("_atom_site_fract_z")

    symbols: List[str] = []
    coords: List[List[float]] = []
    i = data_start
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        if s == "loop_" or s.startswith("_") or s.startswith("data_"):
            break
        try:
            toks = shlex.split(s)
        except ValueError:
            break
        if len(toks) < len(headers):
            break
        try:
            symbols.append(toks[idx_symbol])
            coords.append([float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z])])
        except (ValueError, IndexError):
            break
        i += 1

    return symbols, np.asarray(coords, dtype=float)


def _lattice_matrix(a: float, b: float, c: float,
                    alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    """Return a 3x3 lattice matrix with row lattice vectors."""
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    sg = math.sin(gamma)
    if abs(sg) < 1e-8:
        raise ValueError("Degenerate gamma angle")

    va = np.array([a, 0.0, 0.0], dtype=float)
    vb = np.array([b * math.cos(gamma), b * sg, 0.0], dtype=float)
    cx = c * math.cos(beta)
    cy = c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sg
    cz2 = c * c - cx * cx - cy * cy
    vc = np.array([cx, cy, math.sqrt(max(cz2, 0.0))], dtype=float)
    return np.vstack([va, vb, vc])


def _pair_distance_hist(frac: np.ndarray, lattice: np.ndarray,
                        rmax: float = 8.0, nbins: int = 32) -> np.ndarray:
    """Minimum-image pair-distance histogram using a 27-image lattice search."""
    hist = np.zeros(nbins, dtype=float)
    n = len(frac)
    if n < 2:
        return hist

    shifts = np.array(
        [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=float,
    )
    i_idx, j_idx = np.triu_indices(n, k=1)
    delta = frac[j_idx] - frac[i_idx]
    carts = (delta[:, None, :] + shifts[None, :, :]) @ lattice
    d = np.sqrt(np.sum(carts * carts, axis=-1)).min(axis=1)
    d = d[(d > 0.0) & (d < rmax)]
    if d.size:
        hist, _ = np.histogram(d, bins=np.linspace(0.0, rmax, nbins + 1))
        hist = hist.astype(float)
        hist /= max(hist.sum(), 1.0)
    return hist


def parse_cif_features(cif: str, rdf_bins: int = 32, rdf_rmax: float = 8.0) -> Tuple[int, np.ndarray]:
    """Extract atom count and a lightweight lattice+RDF structural descriptor."""
    a = _read_scalar(cif, "_cell_length_a")
    b = _read_scalar(cif, "_cell_length_b")
    c = _read_scalar(cif, "_cell_length_c")
    alpha = _read_scalar(cif, "_cell_angle_alpha")
    beta = _read_scalar(cif, "_cell_angle_beta")
    gamma = _read_scalar(cif, "_cell_angle_gamma")
    volume = _read_scalar(cif, "_cell_volume")
    _, frac = _parse_atom_loop(cif)
    n_atoms = int(len(frac))

    vals = np.array([a, b, c, alpha, beta, gamma, volume], dtype=float)
    if n_atoms <= 0 or not np.all(np.isfinite(vals)) or min(a, b, c) <= 0:
        # Keep descriptor dimension fixed even for malformed rows.
        return n_atoms, np.zeros(8 + rdf_bins, dtype=float)

    try:
        lattice = _lattice_matrix(a, b, c, alpha, beta, gamma)
        rdf = _pair_distance_hist(frac, lattice, rmax=rdf_rmax, nbins=rdf_bins)
    except Exception:
        rdf = np.zeros(rdf_bins, dtype=float)

    # Scale-free lattice shape + one size feature + RDF.
    gmean = max((a * b * c) ** (1.0 / 3.0), EPS)
    vpa = max(volume / max(n_atoms, 1), EPS)
    desc = np.concatenate([
        np.array([
            a / gmean,
            b / gmean,
            c / gmean,
            alpha / 180.0,
            beta / 180.0,
            gamma / 180.0,
            math.log(vpa),
            min(n_atoms, 20) / 20.0,
        ]),
        rdf,
    ])
    return n_atoms, desc


# -------------------------- Dataset metadata --------------------------------

def parse_elements(value) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if pd.isna(value):
        return []
    s = str(value)
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, (list, tuple)):
            return [str(x) for x in obj]
    except Exception:
        pass
    return re.findall(r"[A-Z][a-z]?", s)


def crystal_system_from_sg(sg) -> str:
    try:
        sg = int(float(sg))
    except Exception:
        return "unknown"
    if 1 <= sg <= 2:
        return "triclinic"
    if 3 <= sg <= 15:
        return "monoclinic"
    if 16 <= sg <= 74:
        return "orthorhombic"
    if 75 <= sg <= 142:
        return "tetragonal"
    if 143 <= sg <= 167:
        return "trigonal"
    if 168 <= sg <= 194:
        return "hexagonal"
    if 195 <= sg <= 230:
        return "cubic"
    return "unknown"


def atom_bin(n: int) -> str:
    if n <= 0:
        return "unknown"
    if n <= 4:
        return "01-04"
    if n <= 8:
        return "05-08"
    if n <= 12:
        return "09-12"
    if n <= 16:
        return "13-16"
    if n <= 20:
        return "17-20"
    return "21+"


def nelem_bin(n: int) -> str:
    if n <= 0:
        return "unknown"
    if n >= 5:
        return "5+"
    return str(n)


def _parse_cif_chunk(start: int, cifs: Sequence[str], rdf_bins: int, rdf_rmax: float):
    """Parse a contiguous chunk of CIFs; returns (start, n_atoms, descs) so results
    can be reassembled in the original row order regardless of completion order."""
    n_atoms: List[int] = []
    descs: List[np.ndarray] = []
    for cif in cifs:
        n, d = parse_cif_features(str(cif), rdf_bins=rdf_bins, rdf_rmax=rdf_rmax)
        n_atoms.append(n)
        descs.append(d)
    return start, n_atoms, descs


def build_metadata(df: pd.DataFrame, rdf_bins: int, rdf_rmax: float,
                   jobs: int = 1) -> Tuple[pd.DataFrame, np.ndarray]:
    out = df.copy()
    out["elements_list"] = out["elements"].map(parse_elements)
    out["n_elements"] = out["elements_list"].map(len)
    out["n_elements_bin"] = out["n_elements"].map(nelem_bin)
    out["crystal_system"] = out["spacegroup_number"].map(crystal_system_from_sg)

    cifs = list(out["cif"].fillna(""))
    total = len(cifs)
    n_atoms: List[int] = [0] * total
    descs: List[np.ndarray] = [np.zeros(8 + rdf_bins, dtype=float)] * total

    if jobs > 1 and total >= 500:
        chunk = max(1, int(math.ceil(total / jobs)))
        from concurrent.futures import ProcessPoolExecutor, as_completed
        done = 0
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(_parse_cif_chunk, s, cifs[s:s + chunk], rdf_bins, rdf_rmax)
                    for s in range(0, total, chunk)]
            for fut in as_completed(futs):
                start, na, de = fut.result()
                n_atoms[start:start + len(na)] = na
                descs[start:start + len(de)] = de
                done += len(na)
                if total >= 5000:
                    print(f"Parsed CIFs: {done}/{total}")
    else:
        done = 0
        for idx, cif in enumerate(cifs):
            n, d = parse_cif_features(str(cif), rdf_bins=rdf_bins, rdf_rmax=rdf_rmax)
            n_atoms[idx] = n
            descs[idx] = d
            if total >= 5000 and (idx + 1) % 2000 == 0:
                print(f"Parsed CIFs: {idx + 1}/{total}")

    out["n_atoms"] = n_atoms
    out["atom_bin"] = out["n_atoms"].map(atom_bin)
    out["stratum"] = (
        out["n_elements_bin"].astype(str)
        + "|" + out["atom_bin"].astype(str)
        + "|" + out["crystal_system"].astype(str)
    )

    X = np.vstack(descs).astype(np.float64)
    # Standardize descriptor dimensions for Euclidean FPS.
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd < 1e-8] = 1.0
    X = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
    return out, X


# -------------------------- Quality / balancing -----------------------------

def element_incidence(df: pd.DataFrame) -> Dict[str, float]:
    c = Counter()
    n = max(len(df), 1)
    for els in df["elements_list"]:
        for e in set(els):
            c[e] += 1
    return {e: v / n for e, v in c.items()}


def add_priority_columns(df: pd.DataFrame, tau: float, low_hull_threshold: float,
                         element_gamma: float, weight_clip: Tuple[float, float],
                         reference_incidence: Dict[str, float] = None) -> pd.DataFrame:
    out = df.copy()
    eh = out["e_above_hull"].astype(float).clip(lower=0.0)
    out["quality_weight"] = np.exp(-eh / max(tau, 1e-8))

    if reference_incidence is None:
        p_full = element_incidence(out)
    else:
        # Correct each pool toward the full-dataset element distribution so that
        # every split part stays representative on its own.
        p_full = reference_incidence
    core = out[out["e_above_hull"] <= low_hull_threshold]
    p_core = element_incidence(core) if len(core) else p_full.copy()

    lo, hi = weight_clip
    corrections = []
    for els in out["elements_list"]:
        vals = []
        for e in set(els):
            pf = p_full.get(e, 0.0)
            pc = p_core.get(e, 0.0)
            ratio = (pf + 1e-6) / (pc + 1e-6)
            vals.append(ratio)
        if vals:
            corr = math.exp(np.mean(np.log(np.maximum(vals, 1e-8)))) ** element_gamma
        else:
            corr = 1.0
        corrections.append(float(np.clip(corr, lo, hi)))

    out["element_correction"] = corrections
    out["selection_priority"] = out["quality_weight"] * out["element_correction"]
    return out


def allocate_quotas(counts: pd.Series, target: int, alpha: float,
                    min_per_stratum: int = 0) -> Dict[str, int]:
    counts = counts.astype(int)
    if target > int(counts.sum()):
        raise ValueError(f"target={target} exceeds available rows={int(counts.sum())}")

    keys = list(counts.index)
    quota = {k: 0 for k in keys}
    remaining = target

    if min_per_stratum > 0 and target >= min_per_stratum * len(keys):
        for k in keys:
            give = min(min_per_stratum, int(counts[k]))
            quota[k] += give
            remaining -= give

    capacity = {k: int(counts[k]) - quota[k] for k in keys}
    while remaining > 0:
        active = [k for k in keys if capacity[k] > 0]
        if not active:
            break
        weights = np.array([max(counts[k], 1) ** alpha for k in active], dtype=float)
        raw = remaining * weights / weights.sum()
        floor = np.floor(raw).astype(int)

        progressed = 0
        for k, q in zip(active, floor):
            add = min(int(q), capacity[k])
            if add > 0:
                quota[k] += add
                capacity[k] -= add
                remaining -= add
                progressed += add
        if remaining <= 0:
            break

        # Largest-remainder pass; if all floors were zero this still progresses.
        frac_order = np.argsort(-(raw - floor))
        for pos in frac_order:
            if remaining <= 0:
                break
            k = active[int(pos)]
            if capacity[k] > 0:
                quota[k] += 1
                capacity[k] -= 1
                remaining -= 1
                progressed += 1
        if progressed == 0:
            raise RuntimeError("Could not allocate all quotas")

    return quota


# ----------------------------- FPS -----------------------------------------

def weighted_fps(X: np.ndarray, priority: np.ndarray, k: int,
                 quality_power: float = 0.25) -> List[int]:
    """Greedy farthest-point sampling with a mild quality multiplier.

    quality_power=0 gives pure FPS after the first point.
    """
    n = len(X)
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []

    p = np.asarray(priority, dtype=float)
    p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    if p.max() <= 0:
        p_norm = np.ones_like(p)
    else:
        p_norm = np.clip(p / p.max(), 1e-8, 1.0)

    first = int(np.argmax(p_norm))
    selected = [first]
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True

    diff = X - X[first]
    min_d2 = np.einsum("ij,ij->i", diff, diff)
    min_d2[first] = 0.0

    for _ in range(1, k):
        d = np.sqrt(np.maximum(min_d2, 0.0))
        dmax = float(d.max())
        if dmax <= 1e-12:
            score = p_norm.copy()
        else:
            score = d / dmax
            if quality_power > 0:
                score *= p_norm ** quality_power
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        selected.append(j)
        chosen[j] = True

        diff = X - X[j]
        d2 = np.einsum("ij,ij->i", diff, diff)
        min_d2 = np.minimum(min_d2, d2)

    return selected


def _select_qb_pool(pool: pd.DataFrame, X: np.ndarray, target: int,
                    low_hull_threshold: float, alpha: float, candidate_factor: float,
                    use_fps: bool, fps_quality_power: float,
                    min_per_stratum: int, rng) -> List[int]:
    """Run stratum balancing + element-corrected FPS selection inside one pool."""
    counts = pool["stratum"].value_counts()
    quotas = allocate_quotas(counts, target, alpha=alpha, min_per_stratum=min_per_stratum)

    selected_global: List[int] = []
    strata = list(quotas.keys())
    rng.shuffle(strata)  # deterministic through seed, avoids systematic ordering bias

    for s in strata:
        q = quotas[s]
        if q <= 0:
            continue
        group_idx = pool.index[pool["stratum"] == s].to_numpy()
        g = pool.loc[group_idx]

        core = g[g["e_above_hull"] <= low_hull_threshold]
        off = g[g["e_above_hull"] > low_hull_threshold]
        want_pool = max(q, int(math.ceil(candidate_factor * q)))

        core_sorted = core.sort_values("selection_priority", ascending=False)
        cand = core_sorted.head(want_pool)
        if len(cand) < q:
            need = q - len(cand)
            supplement = off.sort_values("selection_priority", ascending=False).head(max(need, want_pool - len(cand)))
            cand = pd.concat([cand, supplement], axis=0)
        elif len(cand) < want_pool and len(off):
            supplement = off.sort_values("selection_priority", ascending=False).head(want_pool - len(cand))
            cand = pd.concat([cand, supplement], axis=0)

        cand = cand[~cand.index.duplicated(keep="first")]
        if len(cand) < q:
            # Final safety backfill from the full stratum.
            missing_idx = [i for i in group_idx if i not in set(cand.index)]
            extra = pool.loc[missing_idx].sort_values("selection_priority", ascending=False).head(q - len(cand))
            cand = pd.concat([cand, extra], axis=0)

        cand_idx = cand.index.to_numpy()
        if use_fps and len(cand) > q:
            local_X = X[cand_idx]
            local_p = cand["selection_priority"].to_numpy(float)
            keep_local = weighted_fps(local_X, local_p, q, quality_power=fps_quality_power)
            chosen_idx = cand_idx[np.asarray(keep_local, dtype=int)]
        else:
            chosen_idx = cand.sort_values("selection_priority", ascending=False).head(q).index.to_numpy()

        selected_global.extend(map(int, chosen_idx))

    return selected_global


def select_qb(df: pd.DataFrame, X: np.ndarray, target: int,
              low_hull_threshold: float, alpha: float, candidate_factor: float,
              use_fps: bool, fps_quality_power: float,
              min_per_stratum: int, seed: int,
              on_hull_fraction: float = None, on_hull_eps: float = 1e-8,
              tau: float = 0.02, element_gamma: float = 0.5,
              weight_clip: Tuple[float, float] = (0.5, 2.0)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if on_hull_fraction is not None:
        # Explicit two-pool split: fix the on-hull / near-hull composition instead of
        # letting soft weighting decide it. The rest of the pipeline (stratum quotas,
        # element-distribution correction, FPS) runs independently inside each pool.
        on_mask = df["e_above_hull"].abs() <= on_hull_eps
        near_mask = (df["e_above_hull"] > on_hull_eps) & (df["e_above_hull"] <= low_hull_threshold)
        on_pool = df[on_mask].copy()
        near_pool = df[near_mask].copy()

        desired_on = int(round(target * on_hull_fraction))
        if len(on_pool) < desired_on:
            print(f"Warning: on-hull pool has {len(on_pool)} rows (< desired {desired_on}); using all on-hull rows.")
            desired_on = len(on_pool)
        desired_near = target - desired_on
        if len(near_pool) < desired_near:
            print(f"Warning: near-hull pool has {len(near_pool)} rows (< desired {desired_near}); using all near-hull rows.")
            desired_near = len(near_pool)
            desired_on = min(desired_on, target - desired_near)
        if desired_on + desired_near < target:
            print(f"Warning: only {desired_on + desired_near} low-hull rows available "
                  f"(< target={target}); the remainder will be backfilled.")

        # Element-distribution correction executed inside each candidate pool,
        # always referencing the full-dataset incidence so each part stays representative.
        p_full = element_incidence(df)
        on_pool = add_priority_columns(
            on_pool, tau=tau, low_hull_threshold=low_hull_threshold,
            element_gamma=element_gamma, weight_clip=weight_clip,
            reference_incidence=p_full,
        )
        near_pool = add_priority_columns(
            near_pool, tau=tau, low_hull_threshold=low_hull_threshold,
            element_gamma=element_gamma, weight_clip=weight_clip,
            reference_incidence=p_full,
        )

        sel_on = _select_qb_pool(on_pool, X, desired_on, low_hull_threshold, alpha,
                                 candidate_factor, use_fps, fps_quality_power,
                                 min_per_stratum, rng)
        sel_near = _select_qb_pool(near_pool, X, desired_near, low_hull_threshold, alpha,
                                   candidate_factor, use_fps, fps_quality_power,
                                   min_per_stratum, rng)
        selected_global = list(dict.fromkeys(sel_on + sel_near))
    else:
        selected_global = _select_qb_pool(df, X, target, low_hull_threshold, alpha,
                                          candidate_factor, use_fps, fps_quality_power,
                                          min_per_stratum, rng)

    # Quotas should sum exactly to target. Safety correction for any unexpected mismatch.
    selected_global = list(dict.fromkeys(selected_global))
    if len(selected_global) < target:
        remaining = df.drop(index=selected_global).sort_values("selection_priority", ascending=False)
        selected_global.extend(map(int, remaining.head(target - len(selected_global)).index))
    elif len(selected_global) > target:
        tmp = df.loc[selected_global].sort_values("selection_priority", ascending=False).head(target)
        selected_global = list(map(int, tmp.index))

    return df.loc[selected_global].copy()


# ------------------------------ Reporting ----------------------------------

def js_divergence(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = sorted(set(p) | set(q))
    pv = np.array([p.get(k, 0.0) for k in keys], dtype=float)
    qv = np.array([q.get(k, 0.0) for k in keys], dtype=float)
    if pv.sum() == 0 or qv.sum() == 0:
        return float("nan")
    pv /= pv.sum()
    qv /= qv.sum()
    m = 0.5 * (pv + qv)
    kl_pm = np.sum(np.where(pv > 0, pv * np.log((pv + EPS) / (m + EPS)), 0.0))
    kl_qm = np.sum(np.where(qv > 0, qv * np.log((qv + EPS) / (m + EPS)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def categorical_distribution(series: pd.Series) -> Dict[str, float]:
    vc = series.value_counts(normalize=True, dropna=False)
    return {str(k): float(v) for k, v in vc.items()}


def make_summary(full: pd.DataFrame, sel: pd.DataFrame, args) -> Dict:
    p_full_el = element_incidence(full)
    p_sel_el = element_incidence(sel)
    return {
        "input_rows": int(len(full)),
        "selected_rows": int(len(sel)),
        "mode": args.mode,
        "parameters": vars(args),
        "e_above_hull": {
            "full_mean": float(full["e_above_hull"].mean()),
            "selected_mean": float(sel["e_above_hull"].mean()),
            "selected_median": float(sel["e_above_hull"].median()),
            "selected_on_hull_fraction": float((sel["e_above_hull"].abs() <= args.on_hull_eps).mean()),
            "selected_near_hull_fraction": float(((sel["e_above_hull"] > args.on_hull_eps) & (sel["e_above_hull"] <= args.low_hull_threshold)).mean()),
            "selected_on_hull_count": int((sel["e_above_hull"].abs() <= args.on_hull_eps).sum()),
            "selected_near_hull_count": int(((sel["e_above_hull"] > args.on_hull_eps) & (sel["e_above_hull"] <= args.low_hull_threshold)).sum()),
            "requested_on_hull_fraction": args.on_hull_fraction,
            "selected_low_hull_fraction": float((sel["e_above_hull"] <= args.low_hull_threshold).mean()),
        },
        "distributions": {
            "n_elements_full": categorical_distribution(full["n_elements_bin"]),
            "n_elements_selected": categorical_distribution(sel["n_elements_bin"]),
            "atom_bin_full": categorical_distribution(full["atom_bin"]),
            "atom_bin_selected": categorical_distribution(sel["atom_bin"]),
            "crystal_system_full": categorical_distribution(full["crystal_system"]),
            "crystal_system_selected": categorical_distribution(sel["crystal_system"]),
        },
        "element_incidence_js_divergence": js_divergence(p_full_el, p_sel_el),
        "element_incidence_full": dict(sorted(p_full_el.items())),
        "element_incidence_selected": dict(sorted(p_sel_el.items())),
    }


def validate_columns(df: pd.DataFrame) -> None:
    required = {"material_id", "e_above_hull", "elements", "cif", "spacegroup_number"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def _hm_to_number(hm: str):
    """Convert a Hermann-Mauguin space-group symbol to its International number."""
    try:
        from pymatgen.symmetry.groups import SpaceGroup
        return SpaceGroup(str(hm).strip()).int_number
    except Exception:
        return None


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt alternative CSV schemas (e.g. Alex-MP20) to the expected columns.

    Alex-MP20 style:  e_above_hull -> energy_above_hull,
                      elements     -> chemical_system (hyphen-separated),
                      spacegroup_number -> space_group (H-M symbol, converted
                      via pymatgen; falls back to NaN/unknown if unavailable).
    """
    out = df.copy()
    if "spacegroup_number" not in out.columns and "spacegroup.number" in out.columns:
        # `fieldforge download mp20` / split_mp20.py keep the upstream dotted name.
        out["spacegroup_number"] = out["spacegroup.number"]
    if "e_above_hull" not in out.columns and "energy_above_hull" in out.columns:
        out = out.rename(columns={"energy_above_hull": "e_above_hull"})
    if "elements" not in out.columns and "chemical_system" in out.columns:
        out["elements"] = out["chemical_system"]
    if "spacegroup_number" not in out.columns and "space_group" in out.columns:
        unique = out["space_group"].dropna().unique()
        cache = {s: _hm_to_number(s) for s in unique}
        out["spacegroup_number"] = out["space_group"].map(lambda s: cache.get(s))
    return out


def materialize_dataset(input_csv: Path, selected_ids: Sequence, dataset_root: Path) -> Path:
    """Write <dataset_root>/raw/{train,val,test}.csv for FieldForge training.

    train.csv keeps the original columns and the original row order of ``input_csv``
    (only the selected material_ids); val.csv / test.csv are byte-for-byte copies
    from ``input_csv``'s directory, so the evaluation split is untouched.
    """
    import shutil

    raw_dir = dataset_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(input_csv)
    ids = set(str(x) for x in selected_ids)
    train = full[full["material_id"].astype(str).isin(ids)]
    if len(train) != len(ids):
        raise ValueError(f"materialize: {len(ids)} selected ids but {len(train)} rows found in {input_csv}")
    train.to_csv(raw_dir / "train.csv", index=False)
    for split in ("val", "test"):
        src = input_csv.parent / f"{split}.csv"
        if not src.exists():
            raise FileNotFoundError(f"materialize: {src} not found next to --input; cannot copy the {split} split")
        shutil.copyfile(src, raw_dir / f"{split}.csv")
    return raw_dir


# -------------------------------- Main --------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Construct SFT subsets from MP-20-style CSV data.")
    p.add_argument("--input", required=True, help="MP-20 train CSV. Do NOT use the test split for real SFT training.")
    p.add_argument("--output", default="qb_sft.csv", help="Output selected CSV")
    p.add_argument("--summary", default=None, help="Optional summary JSON path; default=<output>.summary.json")
    p.add_argument("--mode", choices=["random", "on_hull", "low_hull", "qb"], default="qb")
    p.add_argument("--target-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1),
                   help="Parallel CIF-parsing workers (default: CPU count); set 1 for serial parsing. "
                        "Output is identical regardless of this value.")

    # Quality parameters
    p.add_argument("--low-hull-threshold", type=float, default=0.025,
                   help="Core quality threshold in eV/atom")
    p.add_argument("--on-hull-eps", type=float, default=1e-8)
    p.add_argument("--on-hull-fraction", type=float, default=None,
                   help="qb mode only: explicit on-hull fraction of the final subset "
                        "(0..1). E.g. 0.7 => ~70% of rows are exactly on-hull "
                        "(E_hull ~= 0) and ~30% come from 0 < E_hull <= "
                        "--low-hull-threshold; each part is balanced/FPS-selected inside "
                        "its own pool, then merged. Default: None (soft weighting only)")
    p.add_argument("--tau", type=float, default=0.02,
                   help="Soft quality temperature for exp(-E_hull/tau)")

    # Balancing parameters
    p.add_argument("--alpha", type=float, default=0.7,
                   help="Stratum quota exponent: 1 preserves original distribution; <1 mildly flattens it")
    p.add_argument("--element-gamma", type=float, default=0.5,
                   help="Strength of element-distribution correction")
    p.add_argument("--weight-clip-low", type=float, default=0.5)
    p.add_argument("--weight-clip-high", type=float, default=2.0)
    p.add_argument("--min-per-stratum", type=int, default=0)

    # Structural descriptor / FPS
    p.add_argument("--rdf-bins", type=int, default=32)
    p.add_argument("--rdf-rmax", type=float, default=8.0)
    p.add_argument("--candidate-factor", type=float, default=4.0,
                   help="Approximate FPS candidate pool size relative to each stratum quota")
    p.add_argument("--fps-quality-power", type=float, default=0.25,
                   help="0 = pure FPS after the first point; >0 mildly favors quality")
    p.add_argument("--no-fps", action="store_true", help="Disable FPS; use priority ranking inside each stratum")
    p.add_argument("--ids-file", default=None,
                   help="Skip selection: take material_ids from this file (one per line) and only materialize / "
                        "summarize them. configs/sft/mp20_sft_{lowhull,random}_5000_ids.txt are the exact subsets "
                        "behind the reported SFT numbers.")
    p.add_argument("--dataset-root", default=None,
                   help="Also materialize a FieldForge dataset dir: <root>/raw/train.csv = selected rows with the "
                        "original columns (in --input order), <root>/raw/{val,test}.csv copied from the --input "
                        "directory. Point configs/train/sft_dng.yaml's data.data_root at it.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.on_hull_fraction is not None:
        if not (0.0 <= args.on_hull_fraction <= 1.0):
            raise ValueError("--on-hull-fraction must be within [0, 1]")
        if args.mode != "qb":
            print(f"Warning: --on-hull-fraction only applies to --mode qb; ignored for mode={args.mode}")
    in_path = Path(args.input)
    out_path = Path(args.output)
    summary_path = Path(args.summary) if args.summary else out_path.with_suffix(out_path.suffix + ".summary.json")

    df = pd.read_csv(in_path)
    df = normalize_schema(df)
    validate_columns(df)
    # Drop accidental pandas index columns such as "Unnamed: 0".
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed:")].copy()
    df = df.reset_index(drop=True)

    print(f"Loaded {len(df)} rows from {in_path}")
    print("Extracting MP-20 metadata and structural descriptors...")
    df, X = build_metadata(df, rdf_bins=args.rdf_bins, rdf_rmax=args.rdf_rmax, jobs=args.jobs)
    df = add_priority_columns(
        df,
        tau=args.tau,
        low_hull_threshold=args.low_hull_threshold,
        element_gamma=args.element_gamma,
        weight_clip=(args.weight_clip_low, args.weight_clip_high),
    )

    target = min(args.target_size, len(df))
    rng = np.random.default_rng(args.seed)

    if args.ids_file:
        ids = [line.strip() for line in Path(args.ids_file).read_text().splitlines() if line.strip()]
        mask = df["material_id"].astype(str).isin(set(ids))
        if int(mask.sum()) != len(set(ids)):
            raise ValueError(f"--ids-file: {len(set(ids))} ids but {int(mask.sum())} found in {in_path}")
        selected = df[mask].copy()
        args.mode = f"ids:{Path(args.ids_file).name}"
    elif args.mode == "random":
        idx = rng.choice(df.index.to_numpy(), size=target, replace=False)
        selected = df.loc[idx].copy()
    elif args.mode == "on_hull":
        pool = df[df["e_above_hull"].abs() <= args.on_hull_eps]
        if len(pool) < target:
            print(f"Warning: only {len(pool)} on-hull rows available; selecting all of them.")
            selected = pool.copy()
        else:
            selected = pool.sample(n=target, random_state=args.seed).copy()
    elif args.mode == "low_hull":
        pool = df[df["e_above_hull"] <= args.low_hull_threshold]
        if len(pool) < target:
            print(f"Warning: only {len(pool)} low-hull rows available; selecting all of them.")
            selected = pool.copy()
        else:
            # Deterministic quality ranking for the naive low-hull control.
            # Stable sort: 11 959 MP-20 train rows tie at E_hull == 0, so an unstable sort makes the
            # picked 5000 depend on the pandas/numpy build (the campaign subset differs from a
            # mergesort pick by 54 tie rows, all on-hull). Use --ids-file to reproduce it exactly.
            selected = pool.sort_values("e_above_hull", ascending=True, kind="mergesort").head(target).copy()
    else:
        selected = select_qb(
            df,
            X,
            target=target,
            low_hull_threshold=args.low_hull_threshold,
            alpha=args.alpha,
            candidate_factor=args.candidate_factor,
            use_fps=not args.no_fps,
            fps_quality_power=args.fps_quality_power,
            min_per_stratum=args.min_per_stratum,
            seed=args.seed,
            on_hull_fraction=args.on_hull_fraction,
            on_hull_eps=args.on_hull_eps,
            tau=args.tau,
            element_gamma=args.element_gamma,
            weight_clip=(args.weight_clip_low, args.weight_clip_high),
        )

    selected["selection_mode"] = args.mode
    # Keep elements human-readable in the output rather than the temporary parsed Python list.
    if "elements_list" in selected.columns:
        selected = selected.drop(columns=["elements_list"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_path, index=False)

    # Summary uses the parsed elements_list column, so make a temporary selected view from full df.
    sel_for_summary = df.loc[selected.index].copy()
    summary = make_summary(df, sel_for_summary, args)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Selected {len(selected)} rows -> {out_path}")
    print(f"Summary -> {summary_path}")
    if args.dataset_root:
        raw_dir = materialize_dataset(in_path, selected["material_id"].tolist(), Path(args.dataset_root))
        print(f"Dataset dir -> {raw_dir}  (train = {len(selected)} selected rows; val/test copied from {in_path.parent})")
    eh = summary["e_above_hull"]
    print(
        "Selected E_hull: "
        f"mean={eh['selected_mean']:.5f}, "
        f"median={eh['selected_median']:.5f}, "
        f"on-hull={eh['selected_on_hull_fraction']:.3f} ({eh['selected_on_hull_count']}), "
        f"near-hull={eh['selected_near_hull_fraction']:.3f} ({eh['selected_near_hull_count']}), "
        f"<=threshold={eh['selected_low_hull_fraction']:.3f}"
    )
    print(f"Element-incidence JS divergence = {summary['element_incidence_js_divergence']:.6f}")


if __name__ == "__main__":
    main()
