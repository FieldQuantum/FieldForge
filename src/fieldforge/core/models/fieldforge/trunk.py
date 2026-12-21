from __future__ import annotations

import math
import os
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn

from fieldforge.core.models.fieldforge.gem import GeometryEnhancementModule


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None, :]) + shift[:, None, :]


# ---------------------------------------------------------------------------
# Coordinate-based 3D-RoPE  (--coord_pos_mode rope)
#
# Replaces the absolute Fourier coordinate embedding. Each atom's fractional
# coordinate f in [0,1)^3 rotates the per-head q/k vectors before the dot
# product. Frequencies are integer multiples of 2*pi, so rotation is periodic
# under f -> f+1 (seamless wrap at the cell boundary) and the q.k logit depends
# only on (f_n - f_m) mod 1 => atom-atom attention is translation invariant on
# the torus. GEM is untouched and orthogonal to this. The lattice token has no
# coordinate (its row is zero-padded) => identity rotation.
# ---------------------------------------------------------------------------

def split_pairs_3(num_pairs: int) -> tuple[int, int, int]:
    """Distribute ``num_pairs`` rotation pairs across the 3 spatial axes as
    evenly as possible, remainder to the earlier (x, then y) axes.

    e.g. 16 -> (6, 5, 5); 8 -> (3, 3, 2).
    """
    base = num_pairs // 3
    rem = num_pairs % 3
    return (
        base + (1 if rem >= 1 else 0),
        base + (1 if rem >= 2 else 0),
        base,
    )


def build_rope_freqs(head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (axis, omega), each shape (P,) with P = head_dim // 2.

    ``axis[i]`` in {0,1,2} is the fractional axis that rotates dim-pair i.
    ``omega[i] = 2*pi*k`` with dyadic integer wavenumbers k in {1,2,4,...} per
    axis (multi-scale yet exactly 2*pi-periodic). Stored as non-persistent
    buffers on the trunk (never parameters).
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    n_pairs = head_dim // 2
    per_axis = split_pairs_3(n_pairs)
    axis_list: list[int] = []
    omega_list: list[float] = []
    for axis_id, n_a in enumerate(per_axis):
        for j in range(n_a):
            axis_list.append(axis_id)
            omega_list.append(2.0 * math.pi * float(2 ** j))
    axis = torch.tensor(axis_list, dtype=torch.long)
    omega = torch.tensor(omega_list, dtype=torch.float32)
    return axis, omega


def build_rope_tables(
    coords: torch.Tensor,
    axis: torch.Tensor,
    omega: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) rotation tables, each shape (B, L, P).

    ``coords`` is (B, L, 3) fractional (lattice token row = 0 => no rotation).
    Computed in fp32 (bf16 lacks the precision for cos(2*pi*16*f)).
    """
    coords_f = coords.float()
    axis = axis.to(coords_f.device)
    omega = omega.to(coords_f.device)
    f_sel = coords_f[..., axis]  # (B, L, P) gather the rotating frac axis per pair
    theta = f_sel * omega.view(1, 1, -1)
    return torch.cos(theta), torch.sin(theta)


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate q/k by the (cos, sin) tables. t: (B, H, L, Dh); cos/sin: (B, L, P).

    Interleaved-pair convention: pair i = dims (2i, 2i+1). fp32 internally, cast
    back to t.dtype. q and k MUST use the same convention/tables.
    """
    B, H, L, Dh = t.shape
    P = Dh // 2
    orig_dtype = t.dtype
    tf = t.float().reshape(B, H, L, P, 2)
    x0 = tf[..., 0]
    x1 = tf[..., 1]
    c = cos.unsqueeze(1)  # (B, 1, L, P) broadcast over heads
    s = sin.unsqueeze(1)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    out = torch.stack((y0, y1), dim=-1).reshape(B, H, L, Dh)
    return out.to(orig_dtype)


def merge_attn_mask(
    attn_head_bias: torch.Tensor | None,
    pad_mask: torch.Tensor | None,
    *,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Merge GEM head bias (B,H,L,L) and key padding (B,L) into one additive
    float mask for ``F.scaled_dot_product_attention``.

    Padded keys get ``torch.finfo(dtype).min`` (NOT ``-inf``: under bf16/fused
    softmax, ``finite_bias + (-inf)`` can NaN; ``min`` still yields ~0 weight).
    """
    mask = None
    if attn_head_bias is not None:
        mask = attn_head_bias.to(dtype=dtype)
    if pad_mask is not None:
        pm = pad_mask.bool()
        b, length = pm.shape
        neg = torch.finfo(dtype).min
        key_bias = torch.zeros(b, 1, 1, length, dtype=dtype, device=pm.device)
        key_bias = key_bias.masked_fill(pm[:, None, None, :], neg)
        mask = key_bias if mask is None else mask + key_bias
    return mask


class SelfAttention(nn.Module):
    """Self-attention drop-in for ``nn.MultiheadAttention(batch_first=True)``.

    State-dict-compatible: same parameter names (``in_proj_weight`` (3d,d),
    ``in_proj_bias`` (3d,), ``out_proj.weight``/``bias``) so Muon's
    ``ndim==2 & 'trunk.'`` routing is unchanged. With ``rope_cos/rope_sin=None``
    and identical weights+mask, the output matches ``nn.MultiheadAttention`` to
    floating tolerance. RoPE rotates q/k after
    projection, before the dot product.
    """

    def __init__(self, d_model: int, n_heads: int, attn_dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout = float(attn_dropout)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Mirror nn.MultiheadAttention: xavier on the fused in_proj, zero biases.
        # out_proj.weight keeps nn.Linear's default init (as nn.MHA does).
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.constant_(self.in_proj_bias, 0.0)
        nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, length, _ = x.shape
        h, d_h = self.n_heads, self.head_dim
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.split(self.d_model, dim=-1)
        q = q.reshape(b, length, h, d_h).transpose(1, 2)
        k = k.reshape(b, length, h, d_h).transpose(1, 2)
        v = v.reshape(b, length, h, d_h).transpose(1, 2)
        if rope_cos is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)
        if attn_mask is not None and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(q.dtype)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).reshape(b, length, self.d_model)
        return self.out_proj(attn)


class Mlp(nn.Module):
    def __init__(self, d_model: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class AdaLNBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        eps: float = 1e-6,
        use_sandwich_norm: bool = False,
        rope_attention: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, eps=eps, elementwise_affine=False)
        # rope_attention=False (default) keeps the legacy nn.MultiheadAttention
        # path bit-for-bit (zero regression for the fourier mainline). rope mode
        # uses the custom SelfAttention so RoPE can rotate q/k pre-dot-product.
        self.rope_attention = bool(rope_attention)
        if self.rope_attention:
            self.attn = SelfAttention(d_model, n_heads, attn_dropout=attn_dropout)
        else:
            self.attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=attn_dropout, batch_first=True
            )
        self.mlp = Mlp(d_model=d_model, mlp_ratio=mlp_ratio, dropout=dropout)
        self.adaLN_mod = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model, bias=True))
        nn.init.zeros_(self.adaLN_mod[-1].weight)
        nn.init.zeros_(self.adaLN_mod[-1].bias)
        self.n_heads = n_heads
        # Sandwich-norm (a.k.a. NormFormer / CogView): LayerNorm AFTER the
        # sub-layer output, before the gated residual add. Stabilises deep /
        # long training by preventing per-layer activation scale drift.
        # Zero-init for the sub-layer output of attn / mlp is preserved by
        # affine=False (same convention as norm1 / norm2).
        self.use_sandwich_norm = bool(use_sandwich_norm)
        if self.use_sandwich_norm:
            self.norm_post_attn = nn.LayerNorm(d_model, eps=eps, elementwise_affine=False)
            self.norm_post_mlp = nn.LayerNorm(d_model, eps=eps, elementwise_affine=False)
        else:
            self.norm_post_attn = None
            self.norm_post_mlp = None

    def forward(
        self,
        x: torch.Tensor,  # x has shape (Batchsize, Seq_len, d_model)
        t_emb: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        attn_head_bias: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if t_emb.dim() != 2 or t_emb.shape[1] != x.shape[-1]:
            raise RuntimeError(
                f"t_emb must be (B, {x.shape[-1]}), got {tuple(t_emb.shape)}"
            )
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_mod(t_emb).chunk(6, dim=1)
        )
        # This is the AdaLN step: apply a scale and a shift whose parameters are determined by the
        # time/noise embedding; the resulting h is then fed into self.attn for attention.
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        if attn_head_bias is not None:
            if attn_head_bias.dim() != 4:
                raise RuntimeError(
                    f"attn_head_bias must be (B, H, L, L), got {tuple(attn_head_bias.shape)}"
                )
            if attn_head_bias.shape[1] != self.n_heads:
                raise RuntimeError(
                    f"attn_head_bias has {attn_head_bias.shape[1]} heads, expected {self.n_heads}"
                )
            if attn_head_bias.shape[2] != x.shape[1] or attn_head_bias.shape[3] != x.shape[1]:
                raise RuntimeError(
                    "attn_head_bias sequence dims must match token length "
                    f"{x.shape[1]}, got {tuple(attn_head_bias.shape[2:])}"
                )
        if self.rope_attention:
            # Custom SelfAttention: GEM bias + key padding merged into one
            # additive float mask; RoPE rotates q/k inside.
            merged = merge_attn_mask(attn_head_bias, pad_mask, dtype=h.dtype)
            attn_out = self.attn(
                h, attn_mask=merged, rope_cos=rope_cos, rope_sin=rope_sin
            )
        else:
            # Legacy nn.MultiheadAttention path (unchanged).
            attn_mask = None
            if attn_head_bias is not None:
                attn_mask = attn_head_bias.reshape(
                    -1, attn_head_bias.shape[2], attn_head_bias.shape[3]
                ).to(dtype=h.dtype)
            attn_out, _ = self.attn(
                h,
                h,
                h,
                key_padding_mask=pad_mask,
                need_weights=False,
                attn_mask=attn_mask,
            )
        if self.norm_post_attn is not None:
            attn_out = self.norm_post_attn(attn_out)
        x = x + gate_msa[:, None, :] * attn_out
        h = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(h)
        if self.norm_post_mlp is not None:
            mlp_out = self.norm_post_mlp(mlp_out)
        x = x + gate_mlp[:, None, :] * mlp_out
        return x


class TransformerTrunk(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        eps: float = 1e-6,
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
        distance_bias_init: float | None = None,
        use_noise_gate: bool = True,
        gem_per_layer: bool = False,
        use_sandwich_norm: bool = False,
        coord_pos_mode: str = "fourier",
    ) -> None:
        super().__init__()
        if distance_bias_init is not None:
            dist_slope_init = float(distance_bias_init)
        self.use_distance_bias = use_distance_bias
        self.use_edge_bias = use_edge_bias
        self.use_geom_bias = use_distance_bias or use_edge_bias
        self.gem_per_layer = gem_per_layer
        self.share_train_edge_features = False
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.coord_pos_mode = coord_pos_mode
        if self.coord_pos_mode not in {"fourier", "rope"}:
            raise ValueError(f"Unsupported coord_pos_mode: {coord_pos_mode}")
        rope_attention = self.coord_pos_mode == "rope"
        self.lattice_repr = lattice_repr.lower()
        if self.lattice_repr != "y1":
            raise ValueError(
                f"Unsupported lattice_repr: {lattice_repr}. Only 'y1' is supported."
            )
        self.blocks = nn.ModuleList(
            [
                AdaLNBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    eps=eps,
                    use_sandwich_norm=use_sandwich_norm,
                    rope_attention=rope_attention,
                )
                for _ in range(n_layers)
            ]
        )
        if rope_attention:
            # Non-persistent buffers (never parameters): freq table is fixed.
            axis, omega = build_rope_freqs(self.head_dim)
            self.register_buffer("rope_axis", axis, persistent=False)
            self.register_buffer("rope_omega", omega, persistent=False)
        if self.use_geom_bias:
            if self.gem_per_layer:
                self.gems = nn.ModuleList(
                    [
                        GeometryEnhancementModule(
                            n_heads=n_heads,
                            pbc_radius=pbc_radius,
                            use_distance_bias=use_distance_bias,
                            use_edge_bias=use_edge_bias,
                            edge_bias_n_freqs=edge_bias_n_freqs,
                            edge_bias_hidden_dim=edge_bias_hidden_dim,
                            edge_bias_n_rbf=edge_bias_n_rbf,
                            edge_bias_rbf_max=edge_bias_rbf_max,
                            edge_bias_fusion=edge_bias_fusion,
                            lattice_repr=lattice_repr,
                            dist_slope_init=dist_slope_init,
                            use_noise_gate=use_noise_gate,
                        )
                        for _ in range(n_layers)
                    ]
                )
                self.gem = None
            else:
                self.gem = GeometryEnhancementModule(
                    n_heads=n_heads,
                    pbc_radius=pbc_radius,
                    use_distance_bias=use_distance_bias,
                    use_edge_bias=use_edge_bias,
                    edge_bias_n_freqs=edge_bias_n_freqs,
                    edge_bias_hidden_dim=edge_bias_hidden_dim,
                    edge_bias_n_rbf=edge_bias_n_rbf,
                    edge_bias_rbf_max=edge_bias_rbf_max,
                    edge_bias_fusion=edge_bias_fusion,
                    lattice_repr=lattice_repr,
                    dist_slope_init=dist_slope_init,
                    use_noise_gate=use_noise_gate,
                )
                self.gems = None
        else:
            self.gem = None
            self.gems = None
        self.norm_out = nn.LayerNorm(d_model, eps=eps, elementwise_affine=False)

    def compile_blocks(self, *, training_only: bool) -> None:
        """Compile a shared block function without wrapping parameters or changing keys."""
        if not self.blocks:
            return
        eager = type(self.blocks[0]).forward
        compiled = torch.compile(eager, dynamic=False, fullgraph=True)

        def forward(block, *args, **kwargs):
            if training_only and not (block.training and torch.is_grad_enabled()):
                return eager(block, *args, **kwargs)
            return compiled(block, *args, **kwargs)

        for block in self.blocks:
            block.forward = MethodType(forward, block)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        lattice: torch.Tensor | None = None,
        t_sigma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pad_mask is not None and pad_mask.dtype != torch.bool:
            pad_mask = pad_mask.bool()
        if pad_mask is not None and pad_mask.shape[:2] != x.shape[:2]:
            raise RuntimeError(
                f"pad_mask shape {tuple(pad_mask.shape)} does not match x {tuple(x.shape)}"
            )

        # Coordinate RoPE tables: depend only on coords (not layer / GEM /
        # t_sigma), so precompute once and share across all blocks.
        rope_cos = None
        rope_sin = None
        if self.coord_pos_mode == "rope":
            if coords is None:
                raise RuntimeError(
                    "coords must be provided when coord_pos_mode='rope'"
                )
            if coords.shape[0] != x.shape[0]:
                raise RuntimeError(
                    f"coords batch {coords.shape[0]} does not match x batch {x.shape[0]}"
                )
            # Pad zero rows for the non-atom tokens (lattice token) -> identity
            # rotation. F.pad over dim=-2 keeps CUDA-graph / compile happy.
            n_pad = x.shape[1] - coords.shape[1]
            coords_full = F.pad(coords, (0, 0, 0, n_pad))
            rope_cos, rope_sin = build_rope_tables(
                coords_full, self.rope_axis, self.rope_omega, self.head_dim
            )

        attn_head_bias = None
        geom_features = None
        if self.gem is not None or self.gems is not None:
            if coords is None:
                raise RuntimeError(
                    "coords must be provided when distance or edge bias is enabled"
                )
            if lattice is None:
                raise RuntimeError(
                    "lattice must be provided when distance or edge bias is enabled"
                )
            if coords.shape[0] != x.shape[0]:
                raise RuntimeError(
                    f"coords batch {coords.shape[0]} does not match x batch {x.shape[0]}"
                )
            if lattice.shape[0] != x.shape[0]:
                raise RuntimeError(
                    f"lattice batch {lattice.shape[0]} does not match x batch {x.shape[0]}"
                )
            if self.gems is not None:
                # Sampling can run under no_grad while the model is in train mode.
                # Keep the original per-layer graph for gradient updates by default.
                geom_features = self.gems[0].compute_geometry_features(
                    coords=coords,
                    lattice=lattice,
                    share_edges=self.share_train_edge_features or not torch.is_grad_enabled(),
                )
            else:
                attn_head_bias = self.gem(
                    coords=coords,
                    lattice=lattice,
                    pad_mask=pad_mask,
                    seq_len=x.shape[1],
                    t_sigma=t_sigma,
                    out_dtype=x.dtype,
                )
        for layer_idx, block in enumerate(self.blocks):
            if pad_mask is not None:
                x = x.masked_fill(pad_mask[..., None], 0.0)
            if self.gems is not None:
                attn_head_bias = self.gems[layer_idx].forward_from_features(
                    geom_features=geom_features,
                    coords_len=coords.shape[1],
                    pad_mask=pad_mask,
                    seq_len=x.shape[1],
                    t_sigma=t_sigma,
                    out_dtype=x.dtype,
                )
            x = block(
                x,
                t_emb,
                pad_mask=pad_mask,
                attn_head_bias=attn_head_bias,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
            )
        x = self.norm_out(x)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask[..., None], 0.0)
            if os.environ.get("DEBUG"):
                if pad_mask.any() and x[pad_mask].abs().max().item() != 0.0:
                    raise RuntimeError("Padded tokens not zero after trunk.")
        return x
