from __future__ import annotations

import torch


def y1_to_gram(y1: torch.Tensor, cos_clip: float = 0.9999) -> torch.Tensor:
    """
    Convert Y1 lattice encoding to Gram matrix.

    Y1 convention:
      [log a, log b, log c, cos(alpha), cos(beta), cos(gamma)]
    Returns:
      Gram matrix G with shape (..., 3, 3), where d_cart^2 = d_frac^T G d_frac.
    """
    if y1.shape[-1] != 6:
        raise RuntimeError(f"Expected last dim 6 for Y1, got {tuple(y1.shape)}")
    log_a, log_b, log_c = y1[..., 0], y1[..., 1], y1[..., 2]
    cos_alpha = y1[..., 3].clamp(min=-cos_clip, max=cos_clip)
    cos_beta = y1[..., 4].clamp(min=-cos_clip, max=cos_clip)
    cos_gamma = y1[..., 5].clamp(min=-cos_clip, max=cos_clip)

    a = torch.exp(log_a)
    b = torch.exp(log_b)
    c = torch.exp(log_c)

    g00 = a * a
    g11 = b * b
    g22 = c * c
    g01 = a * b * cos_gamma
    g02 = a * c * cos_beta
    g12 = b * c * cos_alpha

    gram = torch.zeros((*y1.shape[:-1], 3, 3), device=y1.device, dtype=y1.dtype)
    gram[..., 0, 0] = g00
    gram[..., 1, 1] = g11
    gram[..., 2, 2] = g22
    gram[..., 0, 1] = g01
    gram[..., 1, 0] = g01
    gram[..., 0, 2] = g02
    gram[..., 2, 0] = g02
    gram[..., 1, 2] = g12
    gram[..., 2, 1] = g12
    return gram


def y1_to_loss_features(
    y1: torch.Tensor,
    num_atoms: torch.Tensor,
    log_len_min: float = -5.0,
    log_len_max: float = 5.0,
    cos_clip: float = 0.999,
) -> torch.Tensor:
    """
    Decode Y1 into loss-space features:
      - lengths normalized by N^(1/3)
      - angles in radians

    Clipping keeps the decode numerically stable when predictions wander
    outside the physically meaningful Y1 range early in training.
    """
    if y1.shape[-1] != 6:
        raise RuntimeError(f"Expected last dim 6 for Y1, got {tuple(y1.shape)}")
    if num_atoms.ndim != 1 or num_atoms.shape[0] != y1.shape[0]:
        raise RuntimeError(
            f"Expected num_atoms shape ({y1.shape[0]},), got {tuple(num_atoms.shape)}"
        )

    log_lengths = y1[..., :3].clamp(min=log_len_min, max=log_len_max)
    cos_angles = y1[..., 3:].clamp(min=-cos_clip, max=cos_clip)

    atom_scale = num_atoms.to(device=y1.device, dtype=y1.dtype).clamp_min(1.0)
    atom_scale = atom_scale.pow(1.0 / 3.0)[:, None]

    lengths = torch.exp(log_lengths) / atom_scale
    angles = torch.acos(cos_angles)
    return torch.cat([lengths, angles], dim=-1)


def lattice_latent_to_y1(latent: torch.Tensor, lattice_repr: str) -> torch.Tensor:
    rep = lattice_repr.lower()
    if rep == "y1":
        return latent
    raise ValueError(f"Unsupported lattice representation: {lattice_repr}")


def lattice_latent_to_gram(latent: torch.Tensor, lattice_repr: str) -> torch.Tensor:
    rep = lattice_repr.lower()
    if rep == "y1":
        return y1_to_gram(latent)
    raise ValueError(f"Unsupported lattice representation: {lattice_repr}")


def y1_to_lattice_latent(y1: torch.Tensor, lattice_repr: str) -> torch.Tensor:
    rep = lattice_repr.lower()
    if rep == "y1":
        return y1
    raise ValueError(f"Unsupported lattice representation: {lattice_repr}")
