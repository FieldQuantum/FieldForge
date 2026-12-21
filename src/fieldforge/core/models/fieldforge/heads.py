from __future__ import annotations

import torch
from torch import nn


class CrystalHeads(nn.Module):
    def __init__(
        self,
        d_model: int,
        vz: int,
        type_out_dim: int | None = None,
    ) -> None:
        super().__init__()
        # type_out_dim = vz + 1: predicts the element type + mask token (vz+1 classes in total)
        if type_out_dim is None:
            type_out_dim = vz + 1
        self.type_head = nn.Linear(d_model, type_out_dim, bias=True)  # atom-type classification head
        self.coord_head = nn.Linear(d_model, 3, bias=True)  # directly predicts the coordinate offset
        self.lattice_head = nn.Linear(d_model, 6, bias=True)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        # h: (B, S, d_model), S = N + 1 (N atoms + 1 lattice token)
        h_atoms = h[:, :-1, :]  # the first N are atom tokens (B, N, d_model)
        h_lat = h[:, -1, :]     # the last one is the lattice token (B, d_model)
        return {
            "type_logits": self.type_head(h_atoms),
            "coord_vel": self.coord_head(h_atoms),
            "lattice_vel": self.lattice_head(h_lat),
        }
