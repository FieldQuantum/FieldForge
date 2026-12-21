"""AMD (Average Minimum Distance) geometric fingerprint + reference-set precomputation.

AMD is an isometry-invariant descriptor of periodic crystals: for every atom in the unit
cell, take the distances to its 1..k nearest neighbours and average over the atoms, giving
a vector of length k. Geometrically similar crystals have similar AMD vectors. It is used
for the continuous creativity reward and as the structural embedding for struct-diversity.
Purely geometric; needs neither energies nor training.
"""
from __future__ import annotations

import numpy as np

from fieldforge.rl.grpo.grpo_reward import reduced_comp

try:
    import amd  # average-minimum-distance; only installed by `uv sync --extra rl`
except ImportError as _exc:
    amd = None
    _AMD_IMPORT_ERROR: ImportError | None = _exc
else:
    _AMD_IMPORT_ERROR = None


def amd_vector(structure, k: int = 100) -> np.ndarray | None:
    """pymatgen Structure -> AMD(k) vector; failure/degenerate -> None."""
    if structure is None:
        return None
    if amd is None:
        # A missing library must fail loudly: swallowing the ImportError would let the
        # creativity / structural-diversity rewards silently degrade to 0; training would
        # run to completion as usual, but the objective would already have changed.
        raise ImportError(
            "average-minimum-distance (`amd`) is required for AMD-based rewards; "
            "install it with `uv sync --extra rl`."
        ) from _AMD_IMPORT_ERROR
    try:
        ps = amd.periodicset_from_pymatgen_structure(structure)
        v = np.asarray(amd.AMD(ps, k), dtype=np.float64)
        if v.shape != (k,) or not np.isfinite(v).all():
            return None
        return v
    except Exception:
        return None


def build_reference_amd(structures, k: int = 100) -> dict:
    """Reference set -> {reduced_comp: [AMD(k), ...]}, grouped by reduced formula."""
    out: dict = {}
    for s in structures:
        rc = reduced_comp(s) if s is not None else None
        if rc is None:
            continue
        v = amd_vector(s, k=k)
        if v is None:
            continue
        out.setdefault(rc, []).append(v)
    return out
