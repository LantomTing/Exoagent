from __future__ import annotations

from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F

from .policy_base import AgentPolicyBase


class DifferentiablePolicy(AgentPolicyBase):
    """
    Baseline differentiable policy (v1).

    This is a small shared encoder + two heads:
      - var_head: scalar gate per variable in [0, 1]
      - lag_head: lag logits normalized to probabilities along lag dimension
    """

    def __init__(
        self,
        *,
        max_lag_k: int,
        hidden_dim: int = 128,
        num_encoder_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(max_lag_k=max_lag_k)
        self.hidden_dim = int(hidden_dim)
        self.num_encoder_layers = max(1, int(num_encoder_layers))
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        for i in range(self.num_encoder_layers):
            layers.extend(
                [
                    nn.LazyLinear(self.hidden_dim) if i == 0 else nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.ReLU(),
                    nn.LayerNorm(self.hidden_dim),
                ]
            )
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))

        self.encoder = nn.Sequential(*layers)
        self.var_head = nn.Linear(self.hidden_dim, 1)
        self.lag_head = nn.Linear(self.hidden_dim, self.lag_dim)

    def _forward_impl(self, stats: Tensor) -> tuple[Tensor, Tensor]:
        # [B, N, S] -> [B*N, S]
        b, n, _ = stats.shape
        x = stats.reshape(-1, stats.shape[-1])
        h = self.encoder(x)
        var_weight = torch.sigmoid(self.var_head(h)).reshape(b, n)
        lag_prob = F.softmax(self.lag_head(h), dim=-1).reshape(b, n, self.lag_dim)
        return var_weight, lag_prob
