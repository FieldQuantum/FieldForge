from __future__ import annotations

import torch
from torch import nn

from fieldforge.core.models.fieldforge.embeddings import FourierCoordEmbedder, LatticeEmbedder, TimeEmbedder
from fieldforge.core.models.fieldforge.trunk import TransformerTrunk
from fieldforge.core.models.fieldforge.heads import CrystalHeads


def mod1(x: torch.Tensor) -> torch.Tensor:
    """Wrap values into [0, 1)."""
    return x - torch.floor(x)


class FieldForgeModel(nn.Module):
    """
    Transformer backbone for FieldForge EDM training on tokenized crystals.

    This keeps the original trunk/head architecture but swaps the token
    embedding to accept continuous (noisy) features:
      - type_feats: (B, N, type_dim) relaxed type features
      - frac_coords: (B, N, 3) fractional coords (wrapped to [0,1) internally)
      - lattice_feats: (B, 6)
    """

    def __init__(
        self,
        d_model: int,#transformer dimension
        n_heads: int,#number of attention heads
        n_layers: int,#number of transformer layers
        vz: int,
        type_dim: int | None = None,
        n_freqs: int = 32,
        coord_embed_mode: str = "rff",
        coord_rff_dim: int | None = None,
        coord_rff_sigma: float = 1.0,
        coord_pos_mode: str = "fourier",
        lattice_embed_mode: str = "rff",
        lattice_rff_dim: int = 256,
        lattice_rff_sigma: float = 5.0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        use_distance_bias: bool = False,
        use_edge_bias: bool = False,
        edge_bias_n_freqs: int = 8,
        edge_bias_hidden_dim: int = 128,
        edge_bias_n_rbf: int = 16,
        edge_bias_rbf_max: float = 2.0,
        edge_bias_fusion: str = "concat",
        pbc_radius: int = 1,
        lattice_repr: str = "y1",
        dist_slope_init: float = -1.0,
        use_noise_gate: bool = True,
        gem_per_layer: bool = False,
        use_sandwich_norm: bool = False,
        use_mirage_infusion: bool = False,
    ) -> None:
        super().__init__()
        self.type_dim = (vz + 1) if type_dim is None else int(type_dim)
        self.use_mirage_infusion = bool(use_mirage_infusion)
        if self.use_mirage_infusion:
            # MiAd: learnable mirage class embedding. Caller (train loop / decode)
            # F.normalize-s this inline so the parameter's norm is irrelevant —
            # init at unit norm random direction so the F.normalize gradient is
            # well-defined from step 0 (vs starting at exact zero).
            raw = torch.randn(self.type_dim)
            self.mirage_embedding = torch.nn.Parameter(raw / raw.norm().clamp_min(1e-8))
        else:
            self.register_parameter("mirage_embedding", None)
        self.type_proj = nn.Sequential(
            nn.Linear(self.type_dim, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )
        # coord_pos_mode: "fourier" keeps the absolute Fourier coordinate
        # embedding (mainline). "rope" drops it entirely; position enters via
        # coordinate 3D-RoPE inside attention (see TransformerTrunk). GEM is
        # orthogonal (controlled by use_distance_bias/use_edge_bias).
        self.coord_pos_mode = coord_pos_mode
        if self.coord_pos_mode not in {"fourier", "rope"}:
            raise ValueError(f"Unsupported coord_pos_mode: {coord_pos_mode}")
        if self.coord_pos_mode == "rope" and (d_model // n_heads) % 2 != 0:
            raise ValueError(
                f"coord_pos_mode='rope' needs an even head_dim, got "
                f"{d_model // n_heads} (d_model={d_model}, n_heads={n_heads})"
            )
        if self.coord_pos_mode == "fourier":
            self.coord_embed = FourierCoordEmbedder(
                d_model=d_model,
                n_freqs=n_freqs,
                mode=coord_embed_mode,
                rff_dim=coord_rff_dim,
                rff_sigma=coord_rff_sigma,
            )
        else:
            # rope mode: no absolute coord embedding => no dead params under DDP,
            # clean state_dict (modes are intentionally not cross-loadable).
            self.coord_embed = None
        self.lattice_embed = LatticeEmbedder(
            d_model=d_model,
            mode=lattice_embed_mode,
            rff_dim=lattice_rff_dim,
            rff_sigma=lattice_rff_sigma,
        )
        # Segment embedding, used to distinguish the different types of token.
        self.segment_embed = nn.Embedding(2, d_model)
        self.time = TimeEmbedder(d_model=d_model)
        # Crystal-system conditioning: index 0 = null/uncond (for CFG dropout),
        # 1..7 = the seven crystal systems. Zero-initialized so that passing a
        # cs label is a no-op until trained => exact zero regression for models
        # that never use it.
        self.cs_embed = nn.Embedding(8, d_model)
        nn.init.zeros_(self.cs_embed.weight)
        self.trunk = TransformerTrunk(
            d_model=d_model,  # Transformer model dimension
            n_heads=n_heads,  # number of attention heads
            n_layers=n_layers,  # number of Transformer layers
            mlp_ratio=mlp_ratio,  # MLP hidden size as a multiple of d_model
            dropout=dropout,  # dropout probability
            attn_dropout=attn_dropout,  # dropout probability of the attention mechanism
            use_distance_bias=use_distance_bias,  # whether to use the distance bias
            use_edge_bias=use_edge_bias,  # whether to use the edge bias
            edge_bias_n_freqs=edge_bias_n_freqs,  # number of frequencies for the edge bias
            edge_bias_hidden_dim=edge_bias_hidden_dim,  # hidden dimension of the edge bias
            edge_bias_n_rbf=edge_bias_n_rbf,  # number of radial basis functions
            edge_bias_rbf_max=edge_bias_rbf_max,  # maximum value of the radial basis functions
            edge_bias_fusion=edge_bias_fusion,
            pbc_radius=pbc_radius,  # periodic boundary condition radius
            lattice_repr=lattice_repr,  # lattice representation
            dist_slope_init=dist_slope_init,  # initial value of the distance slope
            use_noise_gate=use_noise_gate,  # whether to use the noise gate
            gem_per_layer=gem_per_layer,  # whether each layer gets its own geometry enhancement module
            use_sandwich_norm=use_sandwich_norm,
            coord_pos_mode=coord_pos_mode,
        )
        self.heads = CrystalHeads(
            d_model=d_model,
            vz=vz,
            type_out_dim=self.type_dim,
        )

    def forward(
        self,
        type_feats: torch.Tensor,
        frac_coords: torch.Tensor,
        lattice_feats: torch.Tensor,
        pad_mask: torch.Tensor | None,  # (B, N) padding for differing atom counts across samples; True = padding
        t_sigma: torch.Tensor,
        lattice_bias_feats: torch.Tensor | None = None,
        gem_sigma: torch.Tensor | None = None,
        cs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            type_feats: (B, N, type_dim) relaxed type features with padding zeroed.
            frac_coords: (B, N, 3) fractional coords (not necessarily wrapped).
            lattice_feats: (B, 6)
            pad_mask: (B, N) bool where True denotes padding.
            t_sigma: (B,) scalar noise embedding; shared for t_g/t_a.
            lattice_bias_feats: optional (B, 6) lattice features used only for
                geometry-aware attention bias. If None, lattice_feats is used.
            gem_sigma: optional positive noise scale for GEM's noise gate. EDM
                callers leave this unset so it is recovered from c_noise.
        """
        frac_mod = mod1(frac_coords)
        # Add the atom type features and the fractional-coordinate features,
        h_type = self.type_proj(type_feats) + self.segment_embed.weight[0]
        if self.coord_pos_mode == "fourier":
            # rope mode: position is injected via RoPE in the trunk attention,
            # not as an additive embedding here.
            h_type = h_type + self.coord_embed(frac_mod)
        h_lat = self.lattice_embed(lattice_feats) + self.segment_embed.weight[1]
        h_lat = h_lat[:, None, :]
        # Concatenate the atom and lattice features to get one feature vector per token, add the
        # time embedding and padding-mask information, feed it through the transformer trunk, and
        # finally emit the predictions through the separate heads.
        x = torch.cat([h_type, h_lat], dim=1)
        pad_seq = None
        if pad_mask is not None:
            pad_seq = torch.nn.functional.pad(pad_mask.bool(), (0, 1), value=False)
        t_emb = self.time(t_sigma, t_sigma)  # time/noise encoding
        # Crystal-system conditioning, added to the global AdaLN conditioning
        # vector. Zero-initialized embedding => no-op until trained.
        if cs is not None:
            t_emb = t_emb + self.cs_embed(cs.to(dtype=torch.long))
        else:
            # cs_embed is created unconditionally, but a non-conditioned run never
            # reads it. Under DDP that leaves the parameter without a gradient and
            # the reducer aborts ("parameters that were not used in producing
            # loss"). Touch the whole weight with a zero-valued term so it stays in
            # the autograd graph (numerically a no-op) and DDP/Muon see a zero grad.
            t_emb = t_emb + 0.0 * self.cs_embed.weight.sum()
        # In the EDM codepath, t_sigma is the noise embedding c_noise = 0.25 * log(sigma).
        # GEM's noise gate expects sigma (positive, on the same scale as the Karras schedule),
        # so convert back here while keeping the time embedding on c_noise.
        sigma_for_gem = (
            torch.exp(4.0 * t_sigma.to(dtype=torch.float32))
            if gem_sigma is None
            else gem_sigma.to(dtype=torch.float32)
        )
        lattice_for_bias = lattice_feats if lattice_bias_feats is None else lattice_bias_feats
        h = self.trunk(
            x,
            t_emb,
            pad_mask=pad_seq,
            coords=frac_mod,
            lattice=lattice_for_bias,
            t_sigma=sigma_for_gem,
        )
        return self.heads(h)
