from __future__ import annotations

import math
import torch
from torch import nn

_DEBUG = False
if "DEBUG" in __import__("os").environ:
    _DEBUG = True

class TimeEmbedder(nn.Module):
    def __init__(self, d_model: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim * 2, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )

    def _timestep_embedding(self, t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = 2 * math.pi * t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t_g: torch.Tensor, t_a: torch.Tensor) -> torch.Tensor:
        t_g_emb = self._timestep_embedding(t_g, self.freq_dim)
        t_a_emb = self._timestep_embedding(t_a, self.freq_dim)
        t = torch.cat([t_g_emb, t_a_emb], dim=-1)
        return self.mlp(t)


class FourierCoordEmbedder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_freqs: int = 32,
        mode: str = "rff",
        rff_dim: int | None = None,
        rff_sigma: float = 1.0,
    ) -> None:
        """
        Coordinate embedder with switchable deterministic Fourier or Random Fourier Features (RFF).

        Args:
            d_model: output embedding dimension.
            n_freqs: number of deterministic frequencies (when mode="fourier").
            mode: "fourier" (deterministic 1..n_freqs) or "rff" (random Fourier features).
            rff_dim: number of random frequency samples; defaults to n_freqs when None.
            rff_sigma: stddev of the random projection matrix for RFF.
        """
        super().__init__()
        self.mode = mode.lower()

        if self.mode not in {"fourier", "rff"}:
            raise ValueError(f"Unsupported coord embed mode: {mode}")

        if self.mode == "fourier":
            self.n_freqs = n_freqs
            self.register_buffer("freqs", torch.arange(1, n_freqs + 1, dtype=torch.float32))
            in_dim = 6 * n_freqs  # 3 axes, sin+cos
        else:
            self.n_rff = int(rff_dim) if rff_dim is not None else int(n_freqs)
            # Fixed random projection matrix; not trainable but stored as buffer for checkpointing.
            self.register_buffer("proj", torch.randn(3, self.n_rff) * float(rff_sigma))
            in_dim = 2 * self.n_rff  # sin+cos on projected coords

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )

    def forward(self, frac_coords: torch.Tensor) -> torch.Tensor:
        # frac_coords: (B, N, 3), expected in [0,1)
        if self.mode == "fourier":
            # Shape becomes (B, N, 3, n_freqs): each coordinate axis is multiplied by a different
            # frequency, sin and cos are applied to the result, and the outputs of all frequencies
            # are concatenated to form the final feature representation.
            args = 2 * math.pi * frac_coords[..., None] * self.freqs[None, None, None, :]
            sin = torch.sin(args)
            cos = torch.cos(args)
            feats = torch.cat([sin, cos], dim=-1)
            feats = feats.reshape(frac_coords.shape[0], frac_coords.shape[1], -1)
        else:
            # Project coords with fixed random matrix then apply sinusoidal RFF.
            # This projects the 3-d fractional coordinates to n_rff dims; sin and cos of the
            # projection are then concatenated to form the final feature representation.
            proj = frac_coords @ self.proj  # (B, N, n_rff)
            args = 2 * math.pi * proj
            feats = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(feats)


class LatticeEmbedder(nn.Module):
    def __init__(
        self,
        d_model: int,
        mode: str = "rff",
        rff_dim: int = 256,
        rff_sigma: float = 5.0,
    ) -> None:
        """
        Lattice embedder with switchable modes:
          - "mlp": legacy two-layer MLP over raw lattice features (log lengths + cos angles)
          - "rff": random Fourier features with fixed Gaussian projection, followed by MLP
        """
        super().__init__()
        self.mode = mode.lower()
        if self.mode not in {"mlp", "rff"}:
            raise ValueError(f"Unsupported lattice embed mode: {mode}")

        if self.mode == "mlp":
            in_dim = 6
        else:
            self.n_rff = int(rff_dim)
            self.register_buffer("proj", torch.randn(6, self.n_rff) * float(rff_sigma))
            in_dim = 2 * self.n_rff  # sin + cos

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if self.mode == "mlp":
            feats = y
        else:
            proj = y @ self.proj  # (B, n_rff)
            args = 2 * math.pi * proj
            feats = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(feats)


