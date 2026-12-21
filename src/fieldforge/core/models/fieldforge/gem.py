"""Geometry Enhancement Module: generates attention bias from pairwise distances and edge RBFs.

Extracted from trunk.py — this single class took up about half of the original file and is the
main change of FieldForge relative to upstream, so it lives in its own file for easier review.
"""
from __future__ import annotations

from itertools import product

import torch
import torch.nn.functional as F
from torch import nn

from fieldforge.core.datasets.lattice_repr import lattice_latent_to_gram, lattice_latent_to_y1


def _softplus_inverse(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp_min(1e-8)
    return x + torch.log(-torch.expm1(-x))


class GeometryEnhancementModule(nn.Module):
    def __init__(
        self,
        n_heads: int,
        pbc_radius: int = 1,
        use_distance_bias: bool = False,
        use_edge_bias: bool = False,
        edge_bias_n_freqs: int = 8,
        edge_bias_hidden_dim: int = 128,
        edge_bias_n_rbf: int = 16,
        edge_bias_rbf_max: float = 2.0,
        edge_bias_fusion: str = "concat",
        lattice_repr: str = "y1",
        dist_slope_init: float = -1.0,
        use_noise_gate: bool = True,
    ) -> None:
        super().__init__()
        self.use_distance_bias = use_distance_bias
        self.use_edge_bias = use_edge_bias
        self.use_noise_gate = use_noise_gate
        self.n_heads = n_heads
        self.lattice_repr = lattice_repr.lower()
        self.edge_bias_fusion = str(edge_bias_fusion).lower()
        if self.edge_bias_fusion not in {"concat", "film", "metric"}:
            raise ValueError(
                f"Unsupported edge_bias_fusion: {edge_bias_fusion}. "
                "Use 'concat', 'film', or 'metric'."
            )
        if self.lattice_repr != "y1":
            raise ValueError(
                f"Unsupported lattice_repr: {lattice_repr}. Only 'y1' is supported."
            )
        if edge_bias_n_freqs <= 0:
            raise ValueError(f"edge_bias_n_freqs must be > 0, got {edge_bias_n_freqs}")
        if edge_bias_hidden_dim <= 0:
            raise ValueError(
                f"edge_bias_hidden_dim must be > 0, got {edge_bias_hidden_dim}"
            )
        if edge_bias_n_rbf <= 0:
            raise ValueError(f"edge_bias_n_rbf must be > 0, got {edge_bias_n_rbf}")
        if edge_bias_rbf_max <= 0.0:
            raise ValueError(f"edge_bias_rbf_max must be > 0, got {edge_bias_rbf_max}")
        if not (use_distance_bias or use_edge_bias):
            raise ValueError(
                "GeometryEnhancementModule requires use_distance_bias or use_edge_bias."
            )

        pbc_radius = int(pbc_radius)
        if pbc_radius not in {1, 2}:
            raise ValueError(f"pbc_radius must be 1 or 2, got {pbc_radius}")
        self.pbc_radius = pbc_radius

        # These are the periodic-boundary-condition offsets: with pbc_radius=1 there are 27 offsets,
        # one for each point of the 3x3x3 cube relative to the center point (including the center
        # itself); with pbc_radius=2 there are 125 offsets, corresponding to the 5x5x5 cube. They
        # are used when computing minimum-image distances.
        offsets = torch.tensor(
            list(product(range(-pbc_radius, pbc_radius + 1), repeat=3)),
            dtype=torch.float32,
        )
        self.register_buffer(
            "_pbc_offsets",
            offsets.view(1, 1, 1, offsets.shape[0], 3),
            persistent=False,
        )

        if self.use_distance_bias:
            # GEM v2: monotone non-positive slope via -softplus(raw).
            slope_mag = torch.full(
                (1, n_heads, 1, 1),
                fill_value=abs(float(dist_slope_init)),
                dtype=torch.float32,
            ).clamp_min(1e-4)
            self.dist_slope_raw = nn.Parameter(
                _softplus_inverse(slope_mag) + 0.01 * torch.randn_like(slope_mag)
            )

        if self.use_edge_bias:
            self.register_buffer(
                "_edge_freqs",
                torch.arange(1, edge_bias_n_freqs + 1, dtype=torch.float32),
                persistent=False,
            )
            edge_fourier_dim = 6 * edge_bias_n_freqs
            self.register_buffer(
                "_edge_rbf_centers",
                torch.linspace(0.0, edge_bias_rbf_max, edge_bias_n_rbf, dtype=torch.float32),
                persistent=False,
            )
            if edge_bias_n_rbf == 1:
                rbf_gamma = 1.0
            else:
                delta = edge_bias_rbf_max / float(edge_bias_n_rbf - 1)
                rbf_gamma = 1.0 / max(delta * delta, 1e-6)
            self.register_buffer(
                "_edge_rbf_gamma", torch.tensor(rbf_gamma, dtype=torch.float32), persistent=False
            )
            edge_pair_dim = edge_fourier_dim + edge_bias_n_rbf
            # cart Δr_norm Fourier (3 axes × 2 × n_freqs).
            edge_cart_fourier_dim = 6 * edge_bias_n_freqs
            if self.edge_bias_fusion == "concat":
                edge_in_dim = edge_pair_dim + 6
            elif self.edge_bias_fusion == "metric":
                edge_in_dim = edge_pair_dim + edge_cart_fourier_dim
            else:
                edge_in_dim = edge_pair_dim
            self.edge_bias_mlp = nn.Sequential(
                nn.Linear(edge_in_dim, edge_bias_hidden_dim, bias=True),
                nn.SiLU(),
                nn.Linear(edge_bias_hidden_dim, n_heads, bias=True),
            )
            nn.init.zeros_(self.edge_bias_mlp[-1].weight)
            nn.init.zeros_(self.edge_bias_mlp[-1].bias)
            if self.edge_bias_fusion == "film":
                self.edge_film_mlp = nn.Sequential(
                    nn.Linear(7, edge_bias_hidden_dim, bias=True),
                    nn.SiLU(),
                    nn.Linear(edge_bias_hidden_dim, 2 * edge_pair_dim, bias=True),
                )
                nn.init.zeros_(self.edge_film_mlp[-1].weight)
                nn.init.zeros_(self.edge_film_mlp[-1].bias)

        if self.use_noise_gate:
            gate_alpha_init = torch.ones((1, n_heads, 1, 1), dtype=torch.float32)
            self.noise_gate_alpha_raw = nn.Parameter(_softplus_inverse(gate_alpha_init))
            self.noise_gate_beta = nn.Parameter(torch.zeros((1, n_heads, 1, 1)))

    def _sanitize_lattice_latent(self, lattice: torch.Tensor) -> torch.Tensor:
        if lattice.dim() != 2 or lattice.shape[1] != 6:
            raise RuntimeError(f"lattice must be (B, 6), got {tuple(lattice.shape)}")
        lattice_safe = lattice.clone()
        if self.lattice_repr == "y1":
            lattice_safe[:, :3] = lattice_safe[:, :3].clamp(min=-5.0, max=5.0)
            lattice_safe[:, 3:] = lattice_safe[:, 3:].clamp(min=-0.9999, max=0.9999)
            return lattice_safe
        lattice_safe[:, 0] = lattice_safe[:, 0].clamp(min=-5.0, max=5.0)
        lattice_safe[:, 2] = lattice_safe[:, 2].clamp(min=-5.0, max=5.0)
        lattice_safe[:, 5] = lattice_safe[:, 5].clamp(min=-5.0, max=5.0)
        lattice_safe[:, 1] = lattice_safe[:, 1].clamp(min=-10.0, max=10.0)
        lattice_safe[:, 3] = lattice_safe[:, 3].clamp(min=-10.0, max=10.0)
        lattice_safe[:, 4] = lattice_safe[:, 4].clamp(min=-10.0, max=10.0)
        return lattice_safe

    def _lattice_y1_and_gram(self, lattice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lattice_safe = self._sanitize_lattice_latent(lattice)
        lattice_y1 = lattice_latent_to_y1(lattice_safe, lattice_repr=self.lattice_repr)
        lattice_y1 = lattice_y1.clone()
        lattice_y1[:, :3] = lattice_y1[:, :3].clamp(min=-5.0, max=5.0)
        lattice_y1[:, 3:] = lattice_y1[:, 3:].clamp(min=-0.9999, max=0.9999)
        gram = lattice_latent_to_gram(lattice_safe, lattice_repr=self.lattice_repr)
        return (
            torch.nan_to_num(lattice_y1, nan=0.0, posinf=0.0, neginf=0.0),
            torch.nan_to_num(gram, nan=0.0, posinf=0.0, neginf=0.0),
        )

    def _pairwise_min_image_geometry(
        self, coords: torch.Tensor, lattice: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if coords.dim() != 3:
            raise RuntimeError(f"coords must be (B, N, 3), got {tuple(coords.shape)}")
        b, _, c = coords.shape
        if c != 3:
            raise RuntimeError("coords last dimension must be 3 (fractional coordinates)")
        if lattice.shape[0] != b:
            raise RuntimeError(
                f"lattice batch {lattice.shape[0]} does not match coords batch {b}"
            )

        coords_f = coords.to(dtype=torch.float32)
        lattice_f = lattice.to(dtype=torch.float32)
        lattice_y1, gram = self._lattice_y1_and_gram(lattice_f)
        gram = gram.to(dtype=coords_f.dtype)

        delta = coords_f[:, :, None, :] - coords_f[:, None, :, :]  # frac-coord differences (B, N, N, 3)
        offsets = self._pbc_offsets.to(device=coords_f.device, dtype=coords_f.dtype)
        delta_images = delta[:, :, :, None, :] + offsets
        dist2_images = torch.einsum(
            "bnmki,bij,bnmkj->bnmk", delta_images, gram, delta_images
        )  # (B, N, N, offsets): search over all offsets for the minimum distance
        min_idx = dist2_images.argmin(dim=-1, keepdim=True)
        min_dist2 = torch.gather(dist2_images, dim=-1, index=min_idx).squeeze(-1)
        min_dist2 = min_dist2.clamp_min(0.0)
        gather_idx = min_idx[..., None].expand(-1, -1, -1, 1, 3)
        # fractional displacement corresponding to the minimum real-space distance
        min_delta = torch.gather(delta_images, dim=3, index=gather_idx).squeeze(3)
        # sqrt has an infinite gradient at 0 (d/dx sqrt(x) = 1/(2 sqrt(x)) -> +inf).
        # Coincident atoms (min_dist2 == 0) are common early in CSP training; the
        # +inf backward poisons GEM parameters with NaN that never self-heals —
        # fatal under gem_per_layer (14 independent sinks) and the root cause of a
        # per-layer-GEM CSP run diverging at step 125. Clamp away from zero
        # so the gradient stays finite; the forward value at 0 is unchanged in
        # the limit (sqrt(eps) -> 0).
        min_dist = torch.sqrt(min_dist2.clamp_min(1e-12))
        min_dist2 = torch.nan_to_num(min_dist2, nan=0.0, posinf=0.0, neginf=0.0)

        lengths = torch.exp(lattice_y1[:, :3]).to(dtype=coords_f.dtype)
        cell_scale = lengths.mean(dim=-1).clamp_min(1e-6)
        min_dist_norm = min_dist / cell_scale[:, None, None]
        min_dist_norm = torch.nan_to_num(min_dist_norm, nan=0.0, posinf=0.0, neginf=0.0)

        features = {
            "min_delta": min_delta,
            "min_dist_norm": min_dist_norm,
            "lattice_y1": lattice_y1,
        }

        # Metric fusion needs cart displacement Δr = L^T · Δf (column-vector
        # convention with G = L Lᵀ). We normalise by mean cell length so the
        # input lives roughly in [-0.5, 0.5] like Δf_min.
        if self.use_edge_bias and self.edge_bias_fusion == "metric":
            eye = torch.eye(3, device=gram.device, dtype=gram.dtype)
            chol: torch.Tensor | None = None
            for jitter in (0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2):
                gram_try = gram if jitter == 0.0 else gram + jitter * eye
                chol_try, info = torch.linalg.cholesky_ex(gram_try)
                if int(info.max().item()) == 0:
                    chol = chol_try
                    break
            if chol is None:
                # Severely non-PSD gram (happens at t≈0 when lattice latent
                # is pure noise). Rebuild PSD via eigendecomposition then
                # Cholesky.
                evals, evecs = torch.linalg.eigh(gram)
                evals = evals.clamp_min(1e-6)
                gram_psd = evecs @ torch.diag_embed(evals) @ evecs.transpose(-1, -2)
                chol_try, info = torch.linalg.cholesky_ex(gram_psd + 1e-6 * eye)
                if int(info.max().item()) != 0:
                    chol_try, _ = torch.linalg.cholesky_ex(gram_psd + 1e-3 * eye)
                chol = chol_try
            # Δr_cart[b,n,m,i] = sum_j L[b,j,i] * Δf[b,n,m,j]
            delta_cart = torch.einsum("bji,bnmj->bnmi", chol, min_delta)
            delta_cart_norm = delta_cart / cell_scale[:, None, None, None]
            features["min_delta_cart_norm"] = torch.nan_to_num(
                delta_cart_norm, nan=0.0, posinf=0.0, neginf=0.0
            )
        return features

    @staticmethod
    def _mask_atom_pairwise_bias(
        pair_bias: torch.Tensor, atom_pad_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if atom_pad_mask is None:
            return pair_bias
        if pair_bias.dim() != 4:
            raise RuntimeError(
                f"pair_bias must have 4 dims (B, H, N, N), got {tuple(pair_bias.shape)}"
            )
        pair_bias = pair_bias.masked_fill(atom_pad_mask[:, None, :, None], 0.0)
        pair_bias = pair_bias.masked_fill(atom_pad_mask[:, None, None, :], 0.0)
        return pair_bias

    # Expands the bias to (B, H, L, L). If the input bias_atoms is (B, H, N, N) and seq_len == N,
    # it is returned as is; if seq_len == N + 1 there is one extra token (e.g. the lattice token)
    # that does not take part in the geometric bias, so its row and column in the output matrix
    # must both be zero. This function implements exactly that.
    @staticmethod
    def _expand_atom_head_bias(
        bias_atoms: torch.Tensor, seq_len: int
    ) -> torch.Tensor:
        b, h, n, _ = bias_atoms.shape
        if seq_len == n:
            return bias_atoms
        if seq_len == n + 1:
            bias_full = torch.zeros(
                (b, h, seq_len, seq_len),
                device=bias_atoms.device,
                dtype=bias_atoms.dtype,
            )
            bias_full[:, :, :n, :n] = bias_atoms
            return bias_full
        raise RuntimeError(
            f"seq_len={seq_len} incompatible with coords length {n}; expected {n} or {n+1}."
        )
        

    def _compute_distance_bias_atoms(self, min_dist_norm: torch.Tensor) -> torch.Tensor:
        if not self.use_distance_bias:
            raise RuntimeError(
                "_compute_distance_bias_atoms called when use_distance_bias=False"
            )
        dist_slope = -F.softplus(self.dist_slope_raw)
        return dist_slope * min_dist_norm.unsqueeze(1)

    def _compute_edge_features(
        self,
        min_delta_frac: torch.Tensor,
        min_dist_norm: torch.Tensor,
        lattice_y1: torch.Tensor,
        min_delta_cart_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode fixed pair features once for all GEM layers in this forward."""
        freqs = self._edge_freqs.to(
            device=min_delta_frac.device, dtype=min_delta_frac.dtype
        )
        args = 2.0 * torch.pi * min_delta_frac[..., None] * freqs.view(1, 1, 1, 1, -1)
        edge_fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        b, n, m, _, _ = edge_fourier.shape
        edge_fourier = edge_fourier.reshape(b, n, m, -1)

        centers = self._edge_rbf_centers.to(
            device=min_dist_norm.device, dtype=min_dist_norm.dtype
        )
        gamma = self._edge_rbf_gamma.to(
            device=min_dist_norm.device, dtype=min_dist_norm.dtype
        )
        edge_rbf = torch.exp(
            -gamma * (min_dist_norm.unsqueeze(-1) - centers.view(1, 1, 1, -1)).pow(2)
        )
        edge_pair_feat = torch.cat([edge_fourier, edge_rbf], dim=-1)
        if self.edge_bias_fusion == "concat":
            lattice_feat = lattice_y1[:, None, None, :].to(dtype=min_dist_norm.dtype).expand(
                -1, n, m, -1
            )
            edge_feat = torch.cat([edge_pair_feat, lattice_feat], dim=-1)
        elif self.edge_bias_fusion == "metric":
            if min_delta_cart_norm is None:
                raise RuntimeError(
                    "metric fusion requires min_delta_cart_norm geometry feature."
                )
            cart = min_delta_cart_norm.to(dtype=min_dist_norm.dtype)
            cart_args = 2.0 * torch.pi * cart[..., None] * freqs.view(1, 1, 1, 1, -1)
            cart_fourier = torch.cat([torch.sin(cart_args), torch.cos(cart_args)], dim=-1)
            cart_fourier = cart_fourier.reshape(b, n, m, -1)
            edge_feat = torch.cat([edge_pair_feat, cart_fourier], dim=-1)
        else:
            # FiLM parameters differ across layers. Share only its input.
            return edge_pair_feat
        return edge_feat

    def _compute_edge_bias_atoms(
        self,
        edge_feat: torch.Tensor,
        lattice_y1: torch.Tensor,
        t_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.edge_bias_fusion == "film":
            b = edge_feat.shape[0]
            if t_sigma is None:
                sigma_feat = torch.zeros(
                    (b, 1),
                    device=edge_feat.device,
                    dtype=edge_feat.dtype,
                )
            else:
                sigma = t_sigma
                if sigma.dim() == 0:
                    sigma = sigma.expand(b)
                if sigma.dim() == 2 and sigma.shape[1] == 1:
                    sigma = sigma[:, 0]
                if sigma.shape[0] == 1 and b > 1:
                    sigma = sigma.expand(b)
                if sigma.dim() != 1 or sigma.shape[0] != b:
                    raise RuntimeError(
                        f"t_sigma must broadcast to ({b},), got {tuple(t_sigma.shape)}"
                    )
                sigma_feat = -torch.log(
                    sigma.to(device=edge_feat.device, dtype=torch.float32).clamp_min(1e-8)
                )[:, None].to(dtype=edge_feat.dtype)
            film_cond = torch.cat(
                [lattice_y1.to(dtype=edge_feat.dtype), sigma_feat],
                dim=-1,
            )
            scale_shift = self.edge_film_mlp(film_cond)
            scale_delta, shift = scale_shift.chunk(2, dim=-1)
            edge_feat = (
                edge_feat * (1.0 + scale_delta[:, None, None, :])
                + shift[:, None, None, :]
            )
        edge_bias = self.edge_bias_mlp(edge_feat).permute(0, 3, 1, 2).contiguous()
        diag = torch.diagonal(edge_bias, offset=0, dim1=-2, dim2=-1)
        edge_bias = edge_bias - torch.diag_embed(diag)
        return edge_bias

    def _sigma_gate(
        self,
        t_sigma: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if not self.use_noise_gate:
            return torch.ones((batch_size, self.n_heads, 1, 1), device=device, dtype=dtype)
        if t_sigma is None:
            raise RuntimeError("t_sigma must be provided when geometry bias is enabled.")
        sigma = t_sigma
        if sigma.dim() == 0:
            sigma = sigma.expand(batch_size)
        if sigma.dim() == 2 and sigma.shape[1] == 1:
            sigma = sigma[:, 0]
        if sigma.dim() != 1:
            raise RuntimeError(f"t_sigma must be (B,), got {tuple(sigma.shape)}")
        if sigma.shape[0] == 1 and batch_size > 1:
            sigma = sigma.expand(batch_size)
        if sigma.shape[0] != batch_size:
            raise RuntimeError(
                f"t_sigma batch {sigma.shape[0]} does not match expected batch {batch_size}"
            )
        sigma_safe = sigma.to(device=device, dtype=torch.float32).clamp_min(1e-8)
        sigma_feat = -torch.log(sigma_safe)
        alpha = F.softplus(self.noise_gate_alpha_raw).to(device=device, dtype=torch.float32)
        beta = self.noise_gate_beta.to(device=device, dtype=torch.float32)
        gate = torch.sigmoid(alpha * sigma_feat[:, None, None, None] + beta)
        return gate.to(dtype=dtype)

    def _encode_edges(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        return self._compute_edge_features(
            features["min_delta"],
            features["min_dist_norm"],
            features["lattice_y1"],
            features.get("min_delta_cart_norm"),
        )

    def compute_geometry_features(
        self, coords: torch.Tensor, lattice: torch.Tensor, *, share_edges: bool = True
    ) -> dict[str, torch.Tensor]:
        features = self._pairwise_min_image_geometry(coords, lattice)
        if self.use_edge_bias and share_edges:
            edge = self._encode_edges(features)
            # Linear would autocast this same input in every layer. Keep individual
            # casts for differentiable inputs so their gradients accumulate in fp32.
            if (
                self.edge_bias_fusion != "film"
                and not edge.requires_grad
                and edge.dtype == torch.float32
                and torch.is_autocast_enabled(edge.device.type)
            ):
                edge = edge.to(torch.get_autocast_dtype(edge.device.type))
            features["edge"] = edge
        return features

    def forward_from_features(
        self,
        geom_features: dict[str, torch.Tensor],
        coords_len: int,
        pad_mask: torch.Tensor | None = None,
        seq_len: int | None = None,
        t_sigma: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        if not (self.use_distance_bias or self.use_edge_bias):
            return None

        min_delta = geom_features["min_delta"]
        min_dist_norm = geom_features["min_dist_norm"]
        lattice_y1 = geom_features["lattice_y1"]

        geom_bias_atoms = None
        if self.use_distance_bias:
            geom_bias_atoms = self._compute_distance_bias_atoms(
                min_dist_norm=min_dist_norm,
            )
        if self.use_edge_bias:
            edge_atoms = self._compute_edge_bias_atoms(
                edge_feat=geom_features["edge"] if "edge" in geom_features else self._encode_edges(geom_features),
                lattice_y1=lattice_y1,
                t_sigma=t_sigma,
            )
            geom_bias_atoms = edge_atoms if geom_bias_atoms is None else (geom_bias_atoms + edge_atoms)
        if geom_bias_atoms is None:
            raise RuntimeError("Geometry bias branches produced no output.")

        atom_pad_mask = (
            pad_mask[:, :coords_len].bool() if pad_mask is not None else None
        )
        geom_bias_atoms = self._mask_atom_pairwise_bias(geom_bias_atoms, atom_pad_mask)
        gate = self._sigma_gate(
            t_sigma=t_sigma,
            batch_size=min_delta.shape[0],
            device=geom_bias_atoms.device,
            dtype=geom_bias_atoms.dtype,
        )
        geom_bias_atoms = gate * geom_bias_atoms
        target_seq_len = coords_len if seq_len is None else seq_len
        geom_bias = self._expand_atom_head_bias(geom_bias_atoms, seq_len=target_seq_len)
        if out_dtype is not None:
            geom_bias = geom_bias.to(dtype=out_dtype)
        return geom_bias

    def forward(
        self,
        coords: torch.Tensor,
        lattice: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        seq_len: int | None = None,
        t_sigma: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor | None:
        geom_features = self.compute_geometry_features(
            coords=coords, lattice=lattice, share_edges=False
        )
        return self.forward_from_features(
            geom_features=geom_features,
            coords_len=coords.shape[1],
            pad_mask=pad_mask,
            seq_len=seq_len,
            t_sigma=t_sigma,
            out_dtype=out_dtype,
        )
