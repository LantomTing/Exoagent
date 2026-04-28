from __future__ import annotations

from torch import Tensor
import torch
import torch.nn as nn

from .policy_base import AgentPolicyBase


class LLMPolicy(AgentPolicyBase):
    """
    Mock policy implementation for v1.

    Uses deterministic statistics-only logic and does not call any external service.
    Designed for smoke validation and interface compatibility with DifferentiablePolicy.
    """

    def __init__(self, *, max_lag_k: int, temperature: float = 1.0) -> None:
        super().__init__(max_lag_k=max_lag_k)
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature = float(temperature)
        self.identity = nn.Identity()

    def _forward_impl(self, stats: Tensor) -> tuple[Tensor, Tensor]:
        _ = self.identity(stats)
        # Use baseline correlation as a simple confidence proxy.
        corr = stats[..., 0]
        var_weight = torch.sigmoid(corr)

        # Temperature-scaled softmax on lag correlations (lag0..lagK).
        lag_scores = stats[..., 1:]
        lag_prob = torch.softmax(lag_scores / self.temperature, dim=-1)
        return var_weight, lag_prob
