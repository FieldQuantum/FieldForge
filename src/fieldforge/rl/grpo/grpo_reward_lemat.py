"""LeMat-like reward variants for v646_rope MSUN experiments.

This module is intentionally separate from ``grpo_reward.py`` so older GRPO
runs keep their exact training code path.  The goal here is not to import the
full LeMatBench stack during RL, but to make the reward closer to the final
SUN/MSUN intersection: valid, unique, novel, and metastable at the same time.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from fieldforge.rl.grpo.grpo_amd import amd_vector
from fieldforge.rl.grpo.grpo_reward import (
    comp_valid_scores,
    compute_rewards,
    eval_valid_scores,
    reduced_comp,
    soft_metastable_scores,
    stable_cvar_scores,
    standardized_total,
)


def _chebyshev_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pairwise Chebyshev distance, chunked by caller if needed."""
    return np.max(np.abs(x[:, None, :] - y[None, :, :]), axis=2)


def flatten_reference_amd(reference_amd: dict) -> np.ndarray:
    vals = [v for vs in reference_amd.values() for v in vs]
    if not vals:
        return np.zeros((0, 0), dtype=np.float32)
    return np.asarray(vals, dtype=np.float32)


def reference_repulsion_scores(
    structures,
    *,
    reference_amd: dict,
    amd_k: int = 100,
    scale: float = 0.25,
    chunk: int = 4096,
    scope: str = "global",
) -> torch.Tensor:
    """Continuous novelty proxy: distance to nearest MP20 reference AMD.

    LeMat novelty is structural/fingerprint based.  This reward is a cheap
    structural repulsion proxy using only the existing MP20 reference set.
    """
    out = np.zeros(len(structures), dtype=np.float32)
    scale = max(float(scale), 1e-6)
    if scope not in {"global", "composition"}:
        raise ValueError(f"unknown novelty scope: {scope}")

    gen_by_scope: dict[object, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for i, s in enumerate(structures):
        v = amd_vector(s, k=amd_k) if s is not None else None
        if v is None:
            continue
        key = "__global__" if scope == "global" else reduced_comp(s)
        gen_by_scope[key].append((i, v))

    global_ref = flatten_reference_amd(reference_amd) if scope == "global" else None
    for key, indexed_vectors in gen_by_scope.items():
        ref = (
            global_ref
            if scope == "global"
            else np.asarray(reference_amd.get(key, []), dtype=np.float32)
        )
        if ref is None or ref.size == 0:
            if scope == "composition":
                out[[i for i, _ in indexed_vectors]] = 1.0
            continue
        gen = np.asarray([v for _, v in indexed_vectors], dtype=np.float32)
        nearest = np.full(gen.shape[0], np.inf, dtype=np.float32)
        for start in range(0, ref.shape[0], max(1, int(chunk))):
            d = _chebyshev_matrix(gen, ref[start:start + chunk])
            nearest = np.minimum(nearest, d.min(axis=1))
        out[[i for i, _ in indexed_vectors]] = np.clip(
            nearest / scale, 0.0, 1.0
        )
    return torch.as_tensor(out, dtype=torch.float32)


def continuous_amd_uniqueness_scores(
    structures,
    *,
    amd_k: int = 100,
    scale: float = 0.10,
    scope: str = "composition",
) -> torch.Tensor:
    """Nearest-neighbor AMD uniqueness mapped continuously onto [0, 1]."""
    if scope not in {"global", "composition"}:
        raise ValueError(f"unknown uniqueness scope: {scope}")
    scale = max(float(scale), 1e-6)
    out = np.zeros(len(structures), dtype=np.float32)
    vectors_by_scope: dict[object, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for i, structure in enumerate(structures):
        vector = amd_vector(structure, k=amd_k) if structure is not None else None
        if vector is None:
            continue
        key = "__global__" if scope == "global" else reduced_comp(structure)
        vectors_by_scope[key].append((i, vector))

    for indexed_vectors in vectors_by_scope.values():
        indices = [i for i, _ in indexed_vectors]
        if len(indexed_vectors) == 1:
            out[indices[0]] = 1.0
            continue
        vectors = np.asarray([v for _, v in indexed_vectors], dtype=np.float32)
        distances = _chebyshev_matrix(vectors, vectors)
        np.fill_diagonal(distances, np.inf)
        nearest = distances.min(axis=1)
        out[indices] = np.clip(nearest / scale, 0.0, 1.0)
    return torch.as_tensor(out, dtype=torch.float32)


def amd_uniqueness_scores(
    structures,
    *,
    amd_k: int = 100,
    tol: float = 0.10,
    scope: str = "composition",
) -> torch.Tensor:
    """Binary uniqueness proxy with AMD geometry instead of rounded lattice."""
    out = torch.zeros(len(structures), dtype=torch.float32)
    tol = float(tol)
    seen_global = []
    seen_by_comp: dict = defaultdict(list)
    for i, s in enumerate(structures):
        if s is None:
            continue
        v = amd_vector(s, k=amd_k)
        if v is None:
            continue
        if scope == "global":
            prev = seen_global
        else:
            prev = seen_by_comp[reduced_comp(s)]
        unique = all(float(np.max(np.abs(v - p))) >= tol for p in prev)
        if unique:
            prev.append(v)
            out[i] = 1.0
    return out


def compute_lemat_rewards(
    structures,
    *,
    ehull,
    ehull_aux=None,
    train_reduced: set,
    reference_amd: dict | None = None,
    reference_comp: np.ndarray | None = None,
    amd_k: int = 100,
    mode: str = "exact_msun_product",
    it: int = 0,
    curriculum_a: int = 10,
    curriculum_b: int = 25,
    meta_tau: float = 0.1,
    soft_meta_margin: float = 0.2,
    novelty_scale: float = 0.25,
    novelty_scope: str = "global",
    novelty_binary_threshold: float = 0.60,
    unique_tol: float = 0.10,
    unique_continuous_scale: float = 0.10,
    unique_scope: str = "composition",
    tail_frac: float = 0.35,
    tail_margin: float = 0.10,
    weights: dict[str, float] | None = None,
    base_kwargs: dict | None = None,
    standardize: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute LeMat-like reward modes while preserving old component logging."""
    reference_amd = reference_amd or {}
    w = weights or {}
    base_kwargs = base_kwargs or {}
    comps = compute_rewards(
        structures,
        ehull=ehull,
        train_reduced=train_reduced,
        reference_amd=reference_amd,
        reference_comp=reference_comp,
        amd_k=amd_k,
        meta_tau=meta_tau,
        soft_meta_margin=soft_meta_margin,
        weights=weights,
        standardize=False,
        **base_kwargs,
    )

    e = np.asarray(ehull, dtype=np.float32)
    if ehull_aux is not None:
        e2 = np.asarray(ehull_aux, dtype=np.float32)
        e_meta = np.maximum(e, e2)
        finite_np = np.isfinite(e) & np.isfinite(e2)
    else:
        e_meta = e
        finite_np = np.isfinite(e)
    finite = torch.as_tensor(finite_np.astype(np.float32))

    compv = comp_valid_scores(structures) * finite
    evalv = eval_valid_scores(structures) * finite
    soft_meta = soft_metastable_scores(
        e_meta, tau=meta_tau, margin=soft_meta_margin
    ) * finite
    hard_meta = torch.as_tensor((e_meta <= meta_tau).astype(np.float32)) * finite
    novelty = reference_repulsion_scores(
        structures,
        reference_amd=reference_amd,
        amd_k=amd_k,
        scale=novelty_scale,
        scope=novelty_scope,
    ) * finite
    unique = amd_uniqueness_scores(
        structures,
        amd_k=amd_k,
        tol=unique_tol,
        scope=unique_scope,
    ) * finite
    continuous_unique = continuous_amd_uniqueness_scores(
        structures,
        amd_k=amd_k,
        scale=unique_continuous_scale,
        scope=unique_scope,
    ) * finite
    novel_bin = (novelty >= float(novelty_binary_threshold)).to(torch.float32) * finite
    exact_soft = compv * unique * novelty * soft_meta
    aligned = soft_meta * continuous_unique * novelty
    sparse = compv * unique * novel_bin * hard_meta
    tail_e_meta = np.array(e_meta, dtype=np.float32, copy=True)
    tail_gate = (compv > 0) & (unique > 0) & (novelty > 0) & (finite > 0)
    tail_e_meta[~tail_gate.numpy()] = np.nan
    tail = compv * unique * novelty * stable_cvar_scores(
        tail_e_meta, frac=tail_frac, margin=tail_margin
    ) * finite
    valid_exact_soft = evalv * exact_soft
    valid_tail_e_meta = np.array(e_meta, dtype=np.float32, copy=True)
    valid_tail_gate = tail_gate & (evalv > 0)
    valid_tail_e_meta[~valid_tail_gate.numpy()] = np.nan
    valid_tail = compv * evalv * unique * novelty * stable_cvar_scores(
        valid_tail_e_meta, frac=tail_frac, margin=tail_margin
    ) * finite

    comps["lemat_novelty"] = novelty
    comps["lemat_unique"] = unique
    comps["lemat_continuous_unique"] = continuous_unique
    comps["lemat_aligned_product"] = aligned
    comps["lemat_eval_valid"] = evalv
    comps["lemat_exact_msun"] = exact_soft
    comps["lemat_sparse_msun"] = sparse
    comps["lemat_soft_meta"] = soft_meta
    comps["lemat_tail_msun"] = tail
    comps["lemat_valid_exact_msun"] = valid_exact_soft
    comps["lemat_valid_tail_msun"] = valid_tail

    if mode == "continuous_aligned_msun":
        chosen = {
            "lemat_aligned_product": aligned,
            "lemat_soft_meta": soft_meta,
            "lemat_continuous_unique": continuous_unique,
            "lemat_novelty": novelty,
            "comp_valid": compv,
        }
    elif mode == "exact_msun_product":
        chosen = {
            "lemat_exact_msun": exact_soft,
            "lemat_soft_meta": soft_meta,
            "lemat_novelty": novelty,
            "lemat_unique": unique,
            "comp_valid": compv,
        }
    elif mode == "tail_exact_msun":
        chosen = {
            "lemat_exact_msun": exact_soft,
            "lemat_tail_msun": tail,
            "lemat_soft_meta": soft_meta,
            "lemat_novelty": novelty,
            "lemat_unique": unique,
            "comp_valid": compv,
        }
    elif mode == "valid_tail_exact_msun":
        comps["lemat_exact_msun"] = valid_exact_soft
        comps["lemat_tail_msun"] = valid_tail
        chosen = {
            "lemat_exact_msun": valid_exact_soft,
            "lemat_tail_msun": valid_tail,
            "lemat_soft_meta": soft_meta,
            "lemat_novelty": novelty,
            "lemat_unique": unique,
            "comp_valid": compv,
            "lemat_eval_valid": evalv,
        }
    elif mode == "dual_mlip_consensus":
        chosen = {
            "lemat_exact_msun": exact_soft,
            "lemat_soft_meta": soft_meta,
            "lemat_novelty": novelty,
            "lemat_unique": unique,
            "comp_valid": compv,
        }
    elif mode == "reference_repulsion_novelty":
        chosen = {
            "lemat_novelty": novelty,
            "lemat_unique": unique,
            "lemat_soft_meta": soft_meta,
            "comp_valid": compv,
        }
    elif mode == "sparse_oracle_msun":
        chosen = {
            "lemat_sparse_msun": sparse,
            "lemat_novelty": novelty,
            "lemat_unique": unique,
            "comp_valid": compv,
        }
    elif mode == "curriculum_exact_msun":
        if it < int(curriculum_a):
            chosen = {"lemat_soft_meta": soft_meta, "comp_valid": compv}
        elif it < int(curriculum_b):
            chosen = {
                "lemat_soft_meta": soft_meta,
                "lemat_novelty": novelty,
                "comp_valid": compv,
            }
        else:
            chosen = {
                "lemat_exact_msun": exact_soft,
                "lemat_soft_meta": soft_meta,
                "lemat_novelty": novelty,
                "lemat_unique": unique,
                "comp_valid": compv,
            }
    else:
        raise ValueError(f"unknown lemat reward mode: {mode}")

    if standardize:
        total = standardized_total(chosen, w, finite)
    else:
        total = torch.zeros(len(structures), dtype=torch.float32)
        for name, score in chosen.items():
            total = total + float(w.get(name, 0.0)) * score
    comps["total"] = total
    return comps
