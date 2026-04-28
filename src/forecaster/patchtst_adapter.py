from __future__ import annotations

import torch
from torch import Tensor
import torch.nn as nn

from .base import ForecasterBase


class PatchTSTForecaster(ForecasterBase):
    """
    Minimal PatchTST-compatible v1 adapter.

    This module keeps the required interface for Step 10 while using a compact
    sequence-to-vector backbone so downstream steps can proceed without the full
    upstream PatchTST implementation dependency.
    """

    def __init__(
        self,
        *,
        input_len: int,
        pred_len: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(input_len=input_len, pred_len=pred_len)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        self._encoder = nn.Sequential(
            nn.LazyLinear(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self._proj = nn.Linear(self.hidden_dim, self.pred_len)

    def forward(self, y_hist: Tensor, z_exog: Tensor) -> Tensor:
        if not torch.is_tensor(y_hist) or not torch.is_tensor(z_exog):
            raise TypeError("y_hist and z_exog must be torch.Tensors.")
        if y_hist.ndim != 2:
            raise ValueError(f"y_hist must be 2D [B, T], got {tuple(y_hist.shape)}")
        if z_exog.ndim != 3:
            raise ValueError(f"z_exog must be 3D [B, T, N], got {tuple(z_exog.shape)}")

        if y_hist.shape[1] != self.input_len:
            raise ValueError(
                f"y_hist time length must be {self.input_len}, got {y_hist.shape[1]}"
            )
        if z_exog.shape[1] != self.input_len:
            raise ValueError(
                f"z_exog time length must be {self.input_len}, got {z_exog.shape[1]}"
            )
        if y_hist.shape[0] != z_exog.shape[0]:
            raise ValueError("Batch size mismatch between y_hist and z_exog.")

        if not torch.isfinite(y_hist).all():
            raise ValueError("y_hist contains NaN/Inf.")
        if not torch.isfinite(z_exog).all():
            raise ValueError("z_exog contains NaN/Inf.")

        y_seq = y_hist.unsqueeze(-1)  # [B, T, 1]
        if z_exog.shape[2] > 0:
            feat = torch.cat([y_seq, z_exog], dim=-1)
        else:
            feat = y_seq

        flat = feat.reshape(feat.shape[0], -1)
        hidden = self._encoder(flat)
        y_pred = self._proj(hidden)
        return y_pred
