from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

import torch
from torch import Tensor
import torch.nn as nn


class AgentPolicyBase(nn.Module, ABC):
    """
    Unified interface for all agent policies.

    Input:
        stats: torch.Tensor, shape [B, N, K+2]
          [corr, lag0, lag1, ..., lagK]

    Output:
        var_weight: torch.Tensor, shape [B, N], values in [0, 1]
        lag_prob:   torch.Tensor, shape [B, N, K+1], sum to 1 on lag dim
    """

    def __init__(self, max_lag_k: int) -> None:
        super().__init__()
        if max_lag_k < 0:
            raise ValueError("max_lag_k must be >= 0")
        self.max_lag_k = int(max_lag_k)

    @property
    def lag_dim(self) -> int:
        return self.max_lag_k + 1

    @property
    def expected_stat_dim(self) -> int:
        return self.max_lag_k + 2

    def _validate_input(self, stats: Tensor) -> None:
        if not torch.is_tensor(stats):
            raise TypeError("stats must be a torch.Tensor")
        if stats.ndim != 3:
            raise ValueError(f"stats must be 3D [B, N, S], got shape={tuple(stats.shape)}")
        if not torch.isfinite(stats).all():
            raise ValueError("stats must be finite (no inf / nan).")
        if stats.size(-1) != self.expected_stat_dim:
            raise ValueError(
                f"stats last dim should be {self.expected_stat_dim} (corr + lag0..lag{self.max_lag_k}), "
                f"got {stats.size(-1)}"
            )
        if stats.size(0) == 0:
            raise ValueError("stats batch size must be > 0")
        if stats.size(1) == 0:
            raise ValueError("stats variable count must be > 0")

    def forward(self, stats: Tensor) -> Tuple[Tensor, Tensor]:
        self._validate_input(stats)
        var_weight, lag_prob = self._forward_impl(stats)
        if not torch.isfinite(var_weight).all():
            raise ValueError("var_weight must be finite.")
        if not torch.isfinite(lag_prob).all():
            raise ValueError("lag_prob must be finite.")
        if var_weight.shape[:2] != stats.shape[:2]:
            raise ValueError(
                f"var_weight shape {tuple(var_weight.shape)} mismatches [B, N]={tuple(stats.shape[:2])}"
            )
        if var_weight.min() < 0.0 or var_weight.max() > 1.0:
            raise ValueError(
                f"var_weight must be in [0, 1], got min={var_weight.min().item():.6f}, "
                f"max={var_weight.max().item():.6f}"
            )
        if lag_prob.shape[:2] != stats.shape[:2]:
            raise ValueError(
                f"lag_prob shape {tuple(lag_prob.shape)} mismatches [B, N]={tuple(stats.shape[:2])}"
            )
        if lag_prob.shape[2] != self.lag_dim:
            raise ValueError(f"lag_prob last dim should be {self.lag_dim}, got {lag_prob.shape[2]}")
        if not torch.allclose(lag_prob.sum(-1), torch.ones_like(lag_prob.sum(-1)), atol=1e-4, rtol=1e-4):
            raise ValueError("Each lag_prob row must be normalized to 1 along the lag dimension.")
        return var_weight, lag_prob

    @abstractmethod
    def _forward_impl(self, stats: Tensor) -> Tuple[Tensor, Tensor]:
        """Subclasses return (var_weight, lag_prob)."""
        raise NotImplementedError
