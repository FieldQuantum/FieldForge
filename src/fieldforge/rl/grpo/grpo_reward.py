"""Multi-objective GRPO reward (Phase 1: stability + creativity + comp_valid).

⚠ stability-only reward collapses novelty (policy → MP20-typical = most stable).
So the minimal-meaningful reward is **multi-objective**: stability gives the
frontier-breaking signal, creativity keeps novelty/uniqueness up.

Design choice for RL efficiency: the reward uses **fast, batch-aligned proxies**
(composition-level novelty + fast uniqueness + SMACT validity), NOT the eval's
StructureMatcher/AMD (too slow per-batch-per-iter). The reward only needs to point
the policy; the final eval still uses the gold StructureMatcher novelty. AMD-smoothed
creativity + embedding diversity are Phase-2 upgrades.

Reward components (each (B,), raw; GRPO `group_advantages` standardizes the total):
- stability:  R = -clip(ehull, 0, 1)        ∈ [-1, 0]   (MLFF single-point; injectable)
- creativity: R = 1 if (novel ∧ unique) else 0          (comp-novel + batch-unique)
- comp_valid: R = 1 if SMACT-valid else 0   (free physics prior, no oracle)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Hashable

import numpy as np
import torch

from pymatgen.analysis.structure_matcher import StructureMatcher

from fieldforge.core.metrics.crystal import smact_validity, structure_validity


def reduced_comp(structure) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """(sorted Z tuple, gcd-reduced counts) for a pymatgen Structure; None on failure."""
    try:
        z = [int(s.specie.Z) for s in structure]
        if not z:
            return None
        c = Counter(z)
        elems = tuple(sorted(c))
        counts = np.array([c[e] for e in elems], dtype=int)
        g = int(np.gcd.reduce(counts)) if len(counts) else 1
        return elems, tuple((counts // max(g, 1)).tolist())
    except Exception:
        return None


def build_reduced_set(structures) -> set:
    """Reduced-composition set from a list of reference (train) Structures."""
    out = set()
    for s in structures:
        rc = reduced_comp(s)
        if rc is not None:
            out.add(rc)
    return out


def comp_valid_scores(structures) -> torch.Tensor:
    """SMACT charge-neutrality+electronegativity validity → {0,1} per sample."""
    out = []
    for s in structures:
        rc = reduced_comp(s) if s is not None else None
        if rc is None:
            out.append(0.0)
            continue
        elems, counts = rc
        try:
            out.append(1.0 if smact_validity(list(elems), list(counts)) else 0.0)
        except Exception:
            out.append(0.0)
    return torch.tensor(out, dtype=torch.float32)


def eval_valid_scores(structures) -> torch.Tensor:
    """Eval-style validity: SMACT composition validity AND geometry validity."""
    comp = comp_valid_scores(structures)
    struct_valid = []
    for s in structures:
        if s is None:
            struct_valid.append(0.0)
            continue
        try:
            struct_valid.append(1.0 if structure_validity(s) else 0.0)
        except Exception:
            struct_valid.append(0.0)
    return comp * torch.tensor(struct_valid, dtype=torch.float32)


def creativity_scores(
    structures,
    train_reduced: set,
    *,
    lattice_round: int = 1,
) -> torch.Tensor:
    """novel(comp not in train) ∧ unique(first occurrence in batch) → {0,1}, aligned.

    unique key = (reduced_comp, rounded lattice abc) — a fast structural proxy that
    avoids per-batch StructureMatcher.
    """
    out = torch.zeros(len(structures), dtype=torch.float32)
    seen: set = set()
    for i, s in enumerate(structures):
        rc = reduced_comp(s) if s is not None else None
        if rc is None:
            continue
        novel = rc not in train_reduced
        try:
            abc = tuple(round(x, lattice_round) for x in s.lattice.abc)
        except Exception:
            abc = None
        ukey = (rc, abc)
        unique = ukey not in seen
        seen.add(ukey)
        out[i] = 1.0 if (novel and unique) else 0.0
    return out


def _is_matchable_structure(structure) -> bool:
    try:
        if structure is None or len(structure) == 0:
            return False
        if not np.isfinite(structure.lattice.matrix).all():
            return False
        if not np.isfinite(structure.frac_coords).all():
            return False
        return bool(structure.volume > 1e-6)
    except Exception:
        return False


def _structure_matcher_hash(structure, matcher: StructureMatcher) -> Hashable | None:
    """Composition hash compatible with pymatgen StructureMatcher buckets."""
    if getattr(matcher, "allow_subset", False):
        return None
    comparator = getattr(matcher, "comparator", None) or getattr(
        matcher, "_comparator", None
    )
    if comparator is None or not hasattr(comparator, "get_hash"):
        return None
    ignored = (
        getattr(matcher, "ignored_species", None)
        or getattr(matcher, "_ignored_species", None)
        or ()
    )
    try:
        if ignored:
            structure = structure.copy()
            structure.remove_species(ignored)
        comp_hash = comparator.get_hash(structure.composition)
        hash(comp_hash)
        return comp_hash
    except Exception:
        return None


def _structures_match(a, b, matcher: StructureMatcher) -> bool:
    try:
        return matcher.get_rms_dist(a, b) is not None
    except Exception:
        return False


def build_structure_matcher_index(
    reference_structures,
    matcher: StructureMatcher | None = None,
) -> dict[str, Any]:
    """Prebucket reference structures for strict StructureMatcher novelty reward."""
    matcher = matcher or StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    buckets: dict[Hashable, list[Any]] = defaultdict(list)
    fallback: list[Any] = []
    for s in reference_structures:
        if not _is_matchable_structure(s):
            continue
        key = _structure_matcher_hash(s, matcher)
        if key is None:
            fallback.append(s)
        else:
            buckets[key].append(s)
    bucket_dict = dict(buckets)
    all_refs = [s for refs in bucket_dict.values() for s in refs] + fallback
    return {
        "matcher": matcher,
        "buckets": bucket_dict,
        "fallback": fallback,
        "all": all_refs,
    }


def structure_matcher_creativity_scores(
    structures,
    reference_matcher_index: dict[str, Any],
) -> torch.Tensor:
    """Strict creativity: StructureMatcher unique within batch AND novel vs reference.

    This is much closer to eval novelty than the default AMD/reduced-composition
    proxy, but it is slower and gives a sparse binary signal.
    """
    matcher = reference_matcher_index["matcher"]
    buckets = reference_matcher_index["buckets"]
    fallback = reference_matcher_index["fallback"]
    all_refs = reference_matcher_index.get("all", [])
    out = torch.zeros(len(structures), dtype=torch.float32)

    seen_by_hash: dict[Hashable, list[Any]] = defaultdict(list)
    seen_fallback: list[Any] = []
    for i, s in enumerate(structures):
        if not _is_matchable_structure(s):
            continue
        key = _structure_matcher_hash(s, matcher)
        seen = seen_fallback if key is None else seen_by_hash[key]
        unique = not any(_structures_match(s, prev, matcher) for prev in seen)
        if unique:
            seen.append(s)

        if key is None:
            candidates = all_refs
        else:
            candidates = buckets.get(key, []) + fallback
        novel = not candidates or not any(
            _structures_match(s, ref, matcher) for ref in candidates
        )
        out[i] = 1.0 if unique and novel else 0.0
    return out


def _chebyshev(a, b):
    return float(np.max(np.abs(a - b)))


def _minmax01(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Min-max normalize x to [0,1] over the entries with mask=True (paper: every reward
    component on the same scale).

    The raw leave-one-out marginal utility of diversity is ~1e-4 (flattened by /N); without
    normalization it is negligible relative to creativity (~1) → diversity has no effect →
    mode collapse. Constant / single-sample input → all zeros (no signal).
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    if mask.sum() < 2:
        return out
    v = x[mask]
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12:
        return out
    out[mask] = (x[mask] - lo) / (hi - lo)
    return out


def standardize_reference_amd(reference_amd: dict):
    """Prepare the fixed diversity reference once, preserving composition order."""
    stack = np.stack([v for group in reference_amd.values() for v in group])
    mu, sd = stack.mean(0), stack.std(0) + 1e-6
    return mu, sd, (stack - mu) / sd


def creativity_scores_amd(
    structures,
    train_reduced: set,
    reference_amd: dict,
    *,
    k: int = 100,
    amds: list[np.ndarray | None] | None = None,
    lattice_round: int = 1,
) -> torch.Tensor:
    """AMD-continuous creativity (paper R_creativity).

    u_i=unique (first occurrence within the batch), v_i=novel (reduced comp not in train).
    - u∧v        -> 1.0
    - ¬u∧¬v      -> 0.0
    - otherwise (boundary) -> min AMD Chebyshev distance over the comparison set sharing the
                    same reduced formula (rest of the batch + reference), clipped to 1.0
                    (the more distinct, the higher the score).
    AMD not computable / None -> 0.0.
    """
    from fieldforge.rl.grpo.grpo_amd import amd_vector

    n = len(structures)
    out = torch.zeros(n, dtype=torch.float32)
    seen: set = set()
    rcs = [reduced_comp(s) if s is not None else None for s in structures]
    if amds is None:
        amds = [amd_vector(s, k=k) if s is not None else None for s in structures]
    for i, s in enumerate(structures):
        rc = rcs[i]
        if rc is None:
            continue
        novel = rc not in train_reduced
        try:
            abc = tuple(round(x, lattice_round) for x in s.lattice.abc)
        except Exception:
            abc = None
        ukey = (rc, abc)
        unique = ukey not in seen
        seen.add(ukey)
        if unique and novel:
            out[i] = 1.0
            continue
        if (not unique) and (not novel):
            out[i] = 0.0
            continue
        # boundary case: continuous AMD distance
        vi = amds[i]
        if vi is None:
            out[i] = 0.0
            continue
        comp = [amds[j] for j in range(n) if j != i and rcs[j] == rc and amds[j] is not None]
        comp += list(reference_amd.get(rc, []))
        if not comp:
            out[i] = 1.0  # nothing comparable with the same formula -> treat as unique
            continue
        d = min(_chebyshev(vi, y) for y in comp)
        out[i] = float(min(d, 1.0))
    return out


def novel_unique_components(
    structures,
    train_reduced: set,
    *,
    lattice_round: int = 1,
    use_amd: bool = False,
    amd_k: int = 100,
    amd_tol: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return separate training-time novelty and batch-uniqueness proxies.

    These are deliberately labelled proxies: novelty is reduced-composition
    novelty against the training set, while uniqueness is first occurrence in
    the current rollout batch under either the inexpensive lattice key or AMD.
    Gold StructureMatcher U/N remains an external clean-evaluation metric.
    """

    novel_out = torch.zeros(len(structures), dtype=torch.float32)
    unique_out = torch.zeros(len(structures), dtype=torch.float32)
    if use_amd:
        from fieldforge.rl.grpo.grpo_amd import amd_vector
        seen_amd: dict = {}
        for i, s in enumerate(structures):
            rc = reduced_comp(s) if s is not None else None
            if rc is None:
                continue
            novel_out[i] = 1.0 if rc not in train_reduced else 0.0
            v = amd_vector(s, k=amd_k)
            if v is None:
                continue
            prev = seen_amd.setdefault(rc, [])
            unique = all(_chebyshev(v, y) >= amd_tol for y in prev)
            if unique:
                prev.append(v)
                unique_out[i] = 1.0
        return novel_out, unique_out

    seen: set = set()
    for i, s in enumerate(structures):
        rc = reduced_comp(s) if s is not None else None
        if rc is None:
            continue
        novel_out[i] = 1.0 if rc not in train_reduced else 0.0
        try:
            abc = tuple(round(x, lattice_round) for x in s.lattice.abc)
        except Exception:
            abc = None
        ukey = (rc, abc)
        if ukey not in seen:
            unique_out[i] = 1.0
        seen.add(ukey)
    return novel_out, unique_out


def novel_unique_mask(structures, train_reduced: set, *, lattice_round: int = 1,
                      use_amd: bool = False, amd_k: int = 100,
                      amd_tol: float = 0.1) -> torch.Tensor:
    """{0,1} per sample: comp-novel (reduced comp not in train) ∧ batch-unique.

    The binary endpoint of creativity, exposed separately for the multiplicative gate.
    Two uniqueness criteria:
    - lattice_round (default): first occurrence of (reduced comp, rounded abc). **Cheap but
      easy to game** -- the v28 collapse was exactly the policy generating a few ultra-stable
      modes that "differ in rounded abc → judged unique, yet are geometrically identical".
    - use_amd: unique only if the AMD geometric-fingerprint Chebyshev distance (within the
      reduced-comp group) is ≥ amd_tol. Captures geometry rather than the abc values, closing
      the v28 loophole (v29).
    """
    novelty, uniqueness = novel_unique_components(
        structures,
        train_reduced,
        lattice_round=lattice_round,
        use_amd=use_amd,
        amd_k=amd_k,
        amd_tol=amd_tol,
    )
    return novelty * uniqueness


def anneal_tau(it: int, *, start: float = 0.1, end: float = 0.1,
               anneal_iters: int = 0) -> float:
    """Linear annealing of the metastable threshold τ: over it∈[0,anneal_iters] slide from
    start to end, then hold end.

    Curriculum to rescue SUN: after v22 pushed the mass down to ehull≈0.07, annealing τ
    0.1→~0 lets the whole population "keep walking down", sidestepping the high-variance
    problem of the crisp stable bonus being sparse at cold start (only 1-3 of a batch of 64
    have ehull≤0). anneal_iters<=0 = off (constant start).
    """
    if anneal_iters <= 0:
        return start
    frac = min(max(it / anneal_iters, 0.0), 1.0)
    return end if frac >= 1.0 else start + (end - start) * frac


def apply_deep_relax(ehull, structures, *, deep_steps: int, cutoff: float,
                     relax_fn) -> np.ndarray:
    """Two-stage relaxation: recompute the candidates that are finite and ehull<=cutoff with
    relax_fn(subset, deep_steps).

    The depth gap between relax5 (reward) and relax200 (eval) is fatal at the hard ≤0 line
    (a 0.1 margin can absorb it, 0 cannot); only after the few near-hull candidates are
    relaxed once more, deeply, does the reward align with eval. It also closes the v23-style
    hack: a garbage negative ehull falls into a degenerate basin after deep relaxation → the
    guard inside relax_fn returns nan → penalized. deep_steps<=0 = off (pass-through).
    """
    e = np.asarray(ehull, dtype=np.float32).copy()
    if deep_steps <= 0:
        return e
    idx = [i for i in range(len(e)) if np.isfinite(e[i]) and e[i] <= cutoff]
    if not idx:
        return e
    deep = np.asarray(relax_fn([structures[i] for i in idx], deep_steps),
                      dtype=np.float32)
    for k, i in enumerate(idx):
        e[i] = deep[k]
    return e


def sanitize_ehull(ehull, floor: float = -0.5) -> np.ndarray:
    """Anti-reward-hack: mark physically impossible ehull values as nan (= failure, handed to
    the geometry-gate penalty).

    Degenerate / overlapping-atom structures make the MLFF produce absurdly low energies →
    ehull runs off to garbage values like -38, which metastable (ehull<=0.1) then scores as
    "stable" (v12 empirically diverged this way). Real ehull is rarely below ~-0.1 (a novel
    structure more stable than the current hull is only a few tens of meV), so `floor=-0.5`
    only kills garbage. Non-finite values (nan/inf) are likewise treated as failures.
    """
    e = np.asarray(ehull, dtype=np.float64).copy()
    bad = ~np.isfinite(e) | (e < floor)
    e[bad] = np.nan
    return e


def stability_scores(ehull: np.ndarray | torch.Tensor, clip_hi: float = 1.0,
                     clip_lo: float = 0.0) -> torch.Tensor:
    """R_stability = -clip(ehull, clip_lo, clip_hi). ehull None/NaN → max penalty.

    clip_hi=1 (paper) saturates to -1 for ehull>1 → zero gradient; clip_hi>1 (e.g. 3) gives
    ehull∈[1,hi] a gradient as well.
    clip_lo=0 (original) saturates to 0 for ehull<0 → **no gradient pushes the policy onto
    the hull (ehull<0) → SUN=0**.
    clip_lo<0 (e.g. -0.5) also gives positive reward for ehull<0, higher the more negative →
    forces the policy toward true stability (SUN).
    """
    e = torch.as_tensor(np.asarray(ehull, dtype=np.float32))
    e = torch.nan_to_num(e, nan=clip_hi, posinf=clip_hi, neginf=clip_hi)
    return -torch.clamp(e, clip_lo, clip_hi)


def near_hull_topk_scores(ehull: np.ndarray | torch.Tensor, frac: float = 0.2) -> torch.Tensor:
    """Batch-relative indicator for the lowest-Ehull finite samples."""
    e_np = np.asarray(ehull, dtype=np.float32)
    finite_idx = np.flatnonzero(np.isfinite(e_np))
    out = torch.zeros(len(e_np), dtype=torch.float32)
    if len(finite_idx) == 0 or frac <= 0.0:
        return out
    k = max(1, int(np.ceil(float(frac) * len(finite_idx))))
    k = min(k, len(finite_idx))
    chosen = finite_idx[np.argsort(e_np[finite_idx])[:k]]
    out[torch.as_tensor(chosen, dtype=torch.long)] = 1.0
    return out


def stable_boundary_scores(
    ehull: np.ndarray | torch.Tensor,
    margin: float = 0.03,
) -> torch.Tensor:
    """Dense reward around the strict ehull<=0 stability boundary."""
    margin = max(float(margin), 1e-6)
    e = torch.as_tensor(np.asarray(ehull, dtype=np.float32))
    finite = torch.isfinite(e)
    e = torch.nan_to_num(e, nan=1e3, posinf=1e3, neginf=1e3)
    near_pos = torch.clamp((margin - e) / margin, min=0.0, max=1.0)
    stable_depth = torch.clamp((-e) / margin, min=0.0, max=1.0)
    return (near_pos + stable_depth) * finite.to(torch.float32)


def stable_cvar_scores(
    ehull: np.ndarray | torch.Tensor,
    frac: float = 0.35,
    margin: float = 0.10,
) -> torch.Tensor:
    """Dense boundary/depth reward on the low-Ehull tail of the batch."""
    e_np = np.asarray(ehull, dtype=np.float32)
    finite_idx = np.flatnonzero(np.isfinite(e_np))
    out = torch.zeros(len(e_np), dtype=torch.float32)
    if len(finite_idx) == 0 or frac <= 0.0:
        return out
    k = max(1, int(np.ceil(float(frac) * len(finite_idx))))
    k = min(k, len(finite_idx))
    chosen = finite_idx[np.argsort(e_np[finite_idx])[:k]]
    e = torch.as_tensor(e_np[chosen], dtype=torch.float32)
    margin = max(float(margin), 1e-6)
    score = torch.clamp((margin - e) / margin, min=0.0, max=1.0)
    score = score + torch.clamp((-e) / margin, min=0.0, max=1.0)
    out[torch.as_tensor(chosen, dtype=torch.long)] = score
    return out


def soft_metastable_scores(
    ehull: np.ndarray | torch.Tensor,
    *,
    tau: float = 0.1,
    margin: float = 0.2,
) -> torch.Tensor:
    """Dense metastable reward: 1 below tau, linearly decays to 0 at margin.

    This is for MSUN-first runs: it gives near-miss samples (for example
    ehull=0.12) useful signal without encouraging extra depth below ehull=0.
    """
    tau = float(tau)
    margin = max(float(margin), tau + 1e-6)
    width = margin - tau
    e = torch.as_tensor(np.asarray(ehull, dtype=np.float32))
    finite = torch.isfinite(e)
    e = torch.nan_to_num(e, nan=margin, posinf=margin, neginf=margin)
    score = torch.clamp((margin - e) / width, min=0.0, max=1.0)
    return score * finite.to(torch.float32)


# Paper: creativity/stability/comp_div/struct_div = 1/1/1/0.1.
# comp_valid: cheap physics prior outside the paper (anti-hack), kept at a small weight.
# metastable: crutch, off by default.
DEFAULT_WEIGHTS = {
    "creativity": 1.0, "stability": 1.0,
    "comp_diversity": 1.0, "struct_diversity": 0.1,
    "comp_valid": 0.5, "metastable": 0.0, "stable": 0.0,
    "near_hull_topk": 0.0, "stable_boundary": 0.0, "stable_cvar": 0.0,
    "soft_metastable": 0.0, "msun_product": 0.0,
    "valid_soft_metastable": 0.0, "valid_creativity": 0.0,
}


def standardized_total(comps, weights, finite):
    """Per-component z-score (over the finite samples), then multiply by the weight → the
    **weights** genuinely control the gradient influence.

    Fixes variance-domination: the whole-batch advantage acts on the scalar total, so the
    gradient is dominated by the component with the highest **variance** inside total, not
    the one with the highest **weight**. Under raw rewards, stability (small ehull variance
    across the batch) is swamped by the high-variance diversity/creativity → even
    w_stability=3 cannot move it (v30/v32/v33 empirically). After standardization every
    component has unit variance and the variance of total ∝ w_c² → weight = influence.
    Non-finite samples (geometry-gate failures) are set clearly worst, preserving the
    "failures are pushed down" semantics. n_finite<2 falls back to the raw weighted sum.

    Args:
        comps: dict[name -> (B,) tensor] (the "total" key is ignored).
        weights: dict[name -> float].
        finite: (B,) {0,1} validity mask.
    Returns: (B,) total.
    """
    fmask = finite > 0
    B = finite.shape[0]
    total = torch.zeros(B, dtype=torch.float32)
    if int(fmask.sum().item()) < 2:  # too few to standardize → raw weighted sum
        for name, score in comps.items():
            if name == "total":
                continue
            total = total + float(weights.get(name, 0.0)) * score.to(torch.float32)
        return total
    for name, score in comps.items():
        if name == "total":
            continue
        wc = float(weights.get(name, 0.0))
        if wc == 0.0:
            continue
        score = score.to(torch.float32)
        vals = score[fmask]
        mu = vals.mean()
        sd = vals.std(unbiased=False) + 1e-6
        total = total + wc * (score - mu) / sd
    if (~fmask).any():  # push failed samples to the worst value
        total = torch.where(fmask, total, total[fmask].min() - 1.0)
    return total


def compute_rewards(
    structures,
    *,
    ehull,
    train_reduced: set,
    reference_amd: dict | None = None,
    standardized_amd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    reference_comp: np.ndarray | None = None,
    reference_comp_embedding: np.ndarray | None = None,
    comp_diversity_mode: str = "element_fraction",
    comp_element_embeddings: np.ndarray | None = None,
    amd_k: int = 100,
    stab_clip_hi: float = 1.0,
    stab_clip_lo: float = 0.0,
    meta_tau: float = 0.1,
    nu_gate_bonus: bool = False,
    nu_gate_compv: bool = False,
    nu_amd_uniqueness: bool = False,
    nu_amd_tol: float = 0.1,
    near_hull_topk_frac: float = 0.2,
    stable_boundary_margin: float = 0.03,
    stable_cvar_frac: float = 0.35,
    stable_cvar_margin: float = 0.10,
    soft_meta_margin: float = 0.2,
    creativity_mode: str = "amd",
    validity_mode: str = "smact",
    reference_matcher_index: dict[str, Any] | None = None,
    weights: dict[str, float] | None = None,
    standardize: bool = False,
) -> dict[str, torch.Tensor]:
    """Multi-objective reward. Geometry gate: samples with non-finite ehull (degenerate /
    None / overlapping atoms) receive no composition reward at all.

    Returns:
        {total, stability, creativity, comp_diversity, struct_diversity,
         comp_valid, metastable}, each (B,).
    """
    from fieldforge.rl.grpo.grpo_amd import amd_vector
    from fieldforge.rl.grpo.grpo_diversity import (
        composition_embedding_vector,
        composition_presence_vector,
        composition_vector,
        leave_one_out_diversity,
        leave_one_out_rbf_diversity,
    )

    w = weights or DEFAULT_WEIGHTS
    ref_amd = reference_amd or {}
    ehull_np = np.asarray(ehull, dtype=np.float32)
    finite_np = np.isfinite(ehull_np)
    finite = torch.as_tensor(finite_np, dtype=torch.float32)
    # meta_tau can be annealed (0.1→~0, anneal_tau): the curriculum pulls the mass from just
    # below the 0.1 line down to the hull.
    metastable = torch.as_tensor((ehull_np <= meta_tau).astype(np.float32)) * finite
    soft_metastable = soft_metastable_scores(
        ehull, tau=meta_tau, margin=soft_meta_margin
    ) * finite
    # stable: crisp +1 when ehull≤0 (truly on the hull = SUN). Rescues SUN: the metastable
    # bonus only rewards ≤0.1, so the policy clusters at 0.1 and never goes down to 0; the
    # stable bonus pushes the crisp target onto the hull.
    stable = torch.as_tensor((ehull_np <= 0.0).astype(np.float32)) * finite
    if validity_mode == "smact":
        comp_valid = comp_valid_scores(structures) * finite
    elif validity_mode == "eval":
        comp_valid = eval_valid_scores(structures) * finite
    else:
        raise ValueError(f"unknown validity_mode: {validity_mode}")
    need_nu = nu_gate_bonus or float(w.get("msun_product", 0.0)) != 0.0
    nu = torch.ones(len(structures), dtype=torch.float32)
    if need_nu:
        # Multiplicative gate: crisp bonus × 1[novel∧unique]. Under an additive reward,
        # "sacrifice unique to farm metastable" is a legitimate optimum (v22 unique 0.91↓ /
        # v19 collapsed to 0.17); the gate removes that solution from the reward geometry --
        # duplicate / non-novel samples get no bonus.
        nu = novel_unique_mask(structures, train_reduced,
                               use_amd=nu_amd_uniqueness, amd_k=amd_k,
                               amd_tol=nu_amd_tol)
        if nu_gate_compv:
            # v28: the gate is further multiplied by SMACT validity -- closes the v27 it150
            # comp_val slide (trading composition validity for metastable pays off additively).
            nu = nu * comp_valid
    if nu_gate_bonus:
        metastable = metastable * nu
        soft_metastable = soft_metastable * nu
        stable = stable * nu
    msun_product = soft_metastable * nu * finite

    # Creativity and structural diversity use the same ordered structures.
    gen_amd = [amd_vector(s, k=amd_k) if s is not None else None for s in structures]
    if creativity_mode == "amd":
        creativity = creativity_scores_amd(
            structures, train_reduced, ref_amd, k=amd_k, amds=gen_amd
        ) * finite
    elif creativity_mode == "structure_matcher":
        if reference_matcher_index is None:
            raise ValueError(
                "reference_matcher_index is required for "
                "creativity_mode='structure_matcher'"
            )
        creativity = structure_matcher_creativity_scores(
            structures, reference_matcher_index
        ) * finite
    else:
        raise ValueError(f"unknown creativity_mode: {creativity_mode}")

    # Explicit bounded vNext shaping components. Keeping them separate from the
    # legacy terms makes 4Q + 0.5VM + 0.5VC exact and leaves old weights intact.
    valid_soft_metastable = comp_valid * soft_metastable
    valid_creativity = comp_valid * creativity

    # Composition diversity: keeps the original 95-D element-fraction MMD, and can switch to
    # Chemeleon2-style MMD over Crystalite's fixed element embeddings.
    if comp_diversity_mode == "element_fraction":
        comp_vecs = np.stack([
            composition_vector(s) if s is not None else np.zeros(95)
            for s in structures
        ])
        comp_mmd_kwargs = {}
    elif comp_diversity_mode == "crystalite_embedding":
        if comp_element_embeddings is None:
            raise ValueError(
                "comp_element_embeddings is required for "
                "comp_diversity_mode='crystalite_embedding'"
            )
        comp_vecs = np.stack([
            composition_embedding_vector(s, comp_element_embeddings)
            for s in structures
        ])
        comp_mmd_kwargs = {"degree": 3, "scale_by_dim": True}
    elif comp_diversity_mode in {"hybrid_poly", "hybrid_rbf"}:
        if reference_comp is None or reference_comp_embedding is None:
            raise ValueError(
                f"{comp_diversity_mode} requires fraction and embedding references"
            )
        if comp_element_embeddings is None:
            raise ValueError(
                f"{comp_diversity_mode} requires comp_element_embeddings"
            )
        fraction_vecs = np.stack([
            composition_vector(s) if s is not None else np.zeros(95)
            for s in structures
        ])
        embedding_vecs = np.stack([
            composition_embedding_vector(s, comp_element_embeddings)
            for s in structures
        ])
        if comp_diversity_mode == "hybrid_poly":
            fraction_raw = leave_one_out_diversity(fraction_vecs, reference_comp)
            embedding_raw = leave_one_out_diversity(
                embedding_vecs,
                reference_comp_embedding,
                degree=3,
                scale_by_dim=True,
            )
        else:
            fraction_raw = leave_one_out_rbf_diversity(
                np.sqrt(np.clip(fraction_vecs, 0.0, None)),
                np.sqrt(np.clip(reference_comp, 0.0, None)),
            )
            embedding_norm = np.linalg.norm(embedding_vecs, axis=1, keepdims=True)
            reference_norm = np.linalg.norm(
                reference_comp_embedding, axis=1, keepdims=True
            )
            embedding_raw = leave_one_out_rbf_diversity(
                embedding_vecs / np.maximum(embedding_norm, 1e-12),
                reference_comp_embedding / np.maximum(reference_norm, 1e-12),
            )
        comp_div_raw = 0.5 * (
            _minmax01(fraction_raw, finite_np)
            + _minmax01(embedding_raw, finite_np)
        )
        comp_vecs = None
        comp_mmd_kwargs = None
    elif comp_diversity_mode == "set_rbf":
        comp_vecs = np.stack([
            composition_presence_vector(s) for s in structures
        ])
        comp_mmd_kwargs = {"rbf": True}
    else:
        raise ValueError(
            f"unknown comp_diversity_mode: {comp_diversity_mode}"
        )
    if comp_vecs is not None:
        if reference_comp is not None and reference_comp.shape[0] > 0:
            if comp_mmd_kwargs.pop("rbf", False):
                comp_div_raw = leave_one_out_rbf_diversity(
                    comp_vecs, reference_comp
                )
            else:
                comp_div_raw = leave_one_out_diversity(
                    comp_vecs, reference_comp, **comp_mmd_kwargs
                )
        else:
            comp_div_raw = np.zeros(len(structures))
        comp_div_raw = _minmax01(comp_div_raw, finite_np)
    comp_div = torch.as_tensor(comp_div_raw, dtype=torch.float32) * finite

    # Structural diversity: AMD-vector MMD leave-one-out (reference = all ref AMDs flattened, z-scored)
    ok = [v is not None for v in gen_amd]
    if any(ok) and ref_amd:
        if standardized_amd is None:
            standardized_amd = standardize_reference_amd(ref_amd)
        mu, sd, normalized_ref = standardized_amd
        gen_mat = np.stack([
            (v - mu) / sd if v is not None else np.zeros(amd_k) for v in gen_amd
        ])
        struct_div_raw = leave_one_out_diversity(gen_mat, normalized_ref)
        struct_div_raw = struct_div_raw * np.array(ok, dtype=np.float64)
    else:
        struct_div_raw = np.zeros(len(structures))
    struct_div_raw = _minmax01(struct_div_raw, finite_np & np.array(
        [v is not None for v in gen_amd]))  # bring to a common scale (only samples with computable AMD)
    struct_div = torch.as_tensor(struct_div_raw, dtype=torch.float32) * finite

    comps = {
        "metastable": metastable,
        "soft_metastable": soft_metastable,
        "msun_product": msun_product,
        "valid_soft_metastable": valid_soft_metastable,
        "valid_creativity": valid_creativity,
        "stable": stable,
        "near_hull_topk": near_hull_topk_scores(ehull, frac=near_hull_topk_frac) * finite,
        "stable_boundary": stable_boundary_scores(ehull, margin=stable_boundary_margin) * finite,
        "stable_cvar": stable_cvar_scores(
            ehull, frac=stable_cvar_frac, margin=stable_cvar_margin) * finite,
        "stability": stability_scores(ehull, clip_hi=stab_clip_hi, clip_lo=stab_clip_lo),
        "creativity": creativity,
        "comp_diversity": comp_div,
        "struct_diversity": struct_div,
        "comp_valid": comp_valid,
    }
    if standardize:
        total = standardized_total(comps, w, finite)
    else:
        total = torch.zeros(len(structures), dtype=torch.float32)
        for name, score in comps.items():
            total = total + float(w.get(name, 0.0)) * score
    comps["total"] = total
    return comps
