"""Diversity reward (paper R_diversity): negative kernel MMD + leave-one-out marginal utility.

r_div(X) = -[ 1/(M(M-1)) Σ_{i≠j} K(g_i,g_j)       # penalizes redundancy within the generated batch
              + 1/(N(N-1)) Σ_{i≠j} K(r_i,r_j)      # intrinsic reference diversity (constant)
              - 2/(MN)     Σ_i Σ_j K(g_i,r_j) ]     # encourages alignment with the reference
        = -MMD²(gen, ref)
Per-sample credit uses the leave-one-out marginal utility r̂(g_c)=r_div(X)-r_div(X∖{g_c}); the
intrinsic reference term is a constant and cancels in the difference, so only the within-gen
and cross blocks are needed, which is O(M²) (M = batch size, small).

Computed once for each of two embeddings: composition (element-ratio vector, w_comp=1.0) and
structure (z-scored AMD vector, w_struct=0.1).
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def composition_vector(structure, dim: int = 95) -> np.ndarray:
    """Element-ratio vector: v[Z] = (atoms of element Z)/(total atoms); length dim (upper bound on Z)."""
    z = [int(s.specie.Z) for s in structure]
    v = np.zeros(dim, dtype=np.float64)
    if not z:
        return v
    c = Counter(z)
    tot = float(len(z))
    for e, cnt in c.items():
        if 0 <= e < dim:
            v[e] = cnt / tot
    return v


def composition_embedding_vector(
    structure,
    element_embeddings: np.ndarray,
) -> np.ndarray:
    """Atom-fraction weighted composition embedding for one structure.

    ``element_embeddings[z]`` is the fixed feature for atomic number ``z``;
    row zero is reserved for padding. This mirrors Chemeleon2's mean pooling of
    pretrained atom embeddings while allowing Crystalite's own frozen element
    representation to define the feature space.
    """
    table = np.asarray(element_embeddings)
    if table.ndim != 2 or table.shape[0] < 2:
        raise ValueError(
            "element_embeddings must have shape (max_z + 1, feature_dim)"
        )
    out = np.zeros(table.shape[1], dtype=np.float64)
    if structure is None:
        return out
    try:
        z = [int(site.specie.Z) for site in structure]
    except Exception:
        return out
    if not z:
        return out
    if min(z) <= 0 or max(z) >= table.shape[0]:
        raise ValueError(
            f"atomic number outside embedding table range [1, {table.shape[0] - 1}]"
        )
    return np.asarray(table[z], dtype=np.float64).mean(axis=0)


def composition_presence_vector(structure, dim: int = 95) -> np.ndarray:
    """L2-normalized binary element-set vector for one composition."""
    vector = np.zeros(dim, dtype=np.float64)
    if structure is None:
        return vector
    try:
        atomic_numbers = {
            int(site.specie.Z)
            for site in structure
            if 0 < int(site.specie.Z) < dim
        }
    except Exception:
        return vector
    for atomic_number in atomic_numbers:
        vector[atomic_number] = 1.0
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0.0 else vector


def poly_kernel(
    X: np.ndarray,
    Y: np.ndarray,
    c: float = 1.0,
    degree: int = 2,
    *,
    scale_by_dim: bool = False,
) -> np.ndarray:
    """Polynomial kernel matrix K[i,j] = (X_i·Y_j + c)^degree. X:(M,d) Y:(N,d) -> (M,N)."""
    dot = X @ Y.T
    if scale_by_dim:
        dot = dot / max(int(X.shape[-1]), 1)
    return (dot + c) ** degree


def multiscale_rbf_kernel(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    bandwidths: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8),
) -> np.ndarray:
    """Mean of RBF kernels at fixed composition-scale bandwidths."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if not bandwidths or any(float(value) <= 0.0 for value in bandwidths):
        raise ValueError("RBF bandwidths must be positive")
    distance_sq = np.maximum(
        (X * X).sum(axis=1, keepdims=True)
        + (Y * Y).sum(axis=1, keepdims=True).T
        - 2.0 * (X @ Y.T),
        0.0,
    )
    result = np.zeros_like(distance_sq)
    for bandwidth in bandwidths:
        result += np.exp(-distance_sq / (2.0 * float(bandwidth) ** 2))
    return result / float(len(bandwidths))


def _leave_one_out_from_kernels(Kgg: np.ndarray, Kgr: np.ndarray) -> np.ndarray:
    """Leave-one-out marginal of negative unbiased MMD from kernel matrices."""
    M, N = Kgr.shape
    if M < 2 or N == 0:
        return np.zeros(M, dtype=np.float64)
    Kgg = np.asarray(Kgg, dtype=np.float64).copy()
    np.fill_diagonal(Kgg, 0.0)
    A = float(Kgg.sum())
    B = float(Kgr.sum())

    def rdiv(a: float, b: float, m: int) -> float:
        if m < 2:
            return 0.0
        return -(a / (m * (m - 1)) - 2.0 * b / (m * N))

    full = rdiv(A, B, M)
    out = np.empty(M, dtype=np.float64)
    for index in range(M):
        without_a = A - 2.0 * float(Kgg[index].sum())
        without_b = B - float(Kgr[index].sum())
        out[index] = full - rdiv(without_a, without_b, M - 1)
    return out


def leave_one_out_diversity(
    gen: np.ndarray,
    ref: np.ndarray,
    *,
    c: float = 1.0,
    degree: int = 2,
    scale_by_dim: bool = False,
) -> np.ndarray:
    """Marginal contribution of each generated sample to r_div=-MMD² (the change in r_div
    when that sample is removed), shape (M,).

    r_div(X) = -[ A/(M(M-1)) - 2B/(MN) + const ], A=Σ_{i≠j}Kgg, B=Σ_{ij}Kgr.
    Removing sample c: M-1, A loses 2·Σ_{j≠c}Kgg[c,j], B loses Σ_j Kgr[c,j].
    Returns r̂_c = r_div(X) - r_div(X∖{c}); larger = that sample raises overall diversity more.
    """
    M = gen.shape[0]
    if M < 2 or ref.shape[0] == 0:
        return np.zeros(M, dtype=np.float64)
    Kgg = poly_kernel(
        gen, gen, c=c, degree=degree, scale_by_dim=scale_by_dim
    )
    Kgr = poly_kernel(
        gen, ref, c=c, degree=degree, scale_by_dim=scale_by_dim
    )
    return _leave_one_out_from_kernels(Kgg, Kgr)


def leave_one_out_rbf_diversity(
    gen: np.ndarray,
    ref: np.ndarray,
    *,
    bandwidths: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8),
) -> np.ndarray:
    """Leave-one-out negative-MMD marginal using a multi-scale RBF kernel."""
    M = gen.shape[0]
    if M < 2 or ref.shape[0] == 0:
        return np.zeros(M, dtype=np.float64)
    return _leave_one_out_from_kernels(
        multiscale_rbf_kernel(gen, gen, bandwidths=bandwidths),
        multiscale_rbf_kernel(gen, ref, bandwidths=bandwidths),
    )
