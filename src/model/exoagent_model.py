from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.agent.differentiable_policy import DifferentiablePolicy
from src.agent.llm_policy import LLMPolicy
from src.agent.policy_base import AgentPolicyBase
from src.forecaster.registry import create_forecaster
from src.reconstruction.lag_reconstruct import reconstruct_exogenous
from src.stats.correlation import compute_stats


class ExoAgentModel(nn.Module):
    """
    End-to-end model wrapper for Step 11:
        y_hist + x_hist -> stats -> policy -> exogenous reconstruction -> forecaster -> y_pred
    """

    def __init__(
        self,
        *,
        input_len: int,
        pred_len: int,
        max_lag_k: int,
        policy_type: str = "differentiable",
        backbone: str = "patchtst",
        agent_hidden: int = 128,
        policy_temperature: float = 1.0,
        var_threshold: float = 0.0,
        forecaster_hidden: int = 128,
        forecaster_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)
        self.max_lag_k = int(max_lag_k)
        self.var_threshold = float(var_threshold)

        if self.input_len <= 0:
            raise ValueError(f"input_len must be > 0, got {self.input_len}")
        if self.pred_len <= 0:
            raise ValueError(f"pred_len must be > 0, got {self.pred_len}")
        if self.max_lag_k < 0:
            raise ValueError(f"max_lag_k must be >= 0, got {self.max_lag_k}")

        self.policy: AgentPolicyBase = self._build_policy(
            policy_type=policy_type,
            max_lag_k=self.max_lag_k,
            agent_hidden=agent_hidden,
            policy_temperature=policy_temperature,
        )
        self.forecaster = create_forecaster(
            backbone,
            input_len=self.input_len,
            pred_len=self.pred_len,
            hidden_dim=forecaster_hidden,
            dropout=forecaster_dropout,
        )

    @staticmethod
    def _build_policy(
        *,
        policy_type: str,
        max_lag_k: int,
        agent_hidden: int,
        policy_temperature: float,
    ) -> AgentPolicyBase:
        policy_type_norm = str(policy_type).lower().strip()
        if policy_type_norm == "llm":
            return LLMPolicy(max_lag_k=max_lag_k, temperature=policy_temperature)
        if policy_type_norm == "differentiable":
            return DifferentiablePolicy(
                max_lag_k=max_lag_k,
                hidden_dim=agent_hidden,
            )
        raise ValueError(f"Unsupported policy_type '{policy_type}'.")

    def _validate_inputs(self, y_hist: Tensor, x_hist: Tensor) -> Tuple[Tensor, Tensor]:
        if not torch.is_tensor(y_hist) or not torch.is_tensor(x_hist):
            raise TypeError("y_hist and x_hist must be torch tensors")
        if y_hist.ndim != 2:
            raise ValueError(f"y_hist must be 2D [B, T], got {tuple(y_hist.shape)}")
        if x_hist.ndim != 3:
            raise ValueError(f"x_hist must be 3D [B, T, N], got {tuple(x_hist.shape)}")
        if y_hist.shape[0] != x_hist.shape[0]:
            raise ValueError(
                f"Batch mismatch: y_hist B={y_hist.shape[0]}, x_hist B={x_hist.shape[0]}"
            )
        if y_hist.shape[1] != self.input_len:
            raise ValueError(
                f"y_hist length must equal input_len={self.input_len}, got {y_hist.shape[1]}"
            )
        if x_hist.shape[1] != self.input_len:
            raise ValueError(
                f"x_hist length must equal input_len={self.input_len}, got {x_hist.shape[1]}"
            )
        if y_hist.shape[0] == 0:
            raise ValueError("Batch size must be > 0")
        if x_hist.shape[2] == 0:
            raise ValueError("Variable count N must be > 0")
        if not torch.isfinite(y_hist).all():
            raise ValueError("y_hist contains NaN/Inf")
        if not torch.isfinite(x_hist).all():
            raise ValueError("x_hist contains NaN/Inf")
        return y_hist.to(torch.float32), x_hist.to(torch.float32)

    def _apply_var_threshold(self, var_weight: Tensor) -> Tensor:
        if self.var_threshold <= 0.0:
            return var_weight
        if self.var_threshold >= 1.0:
            return (var_weight >= 1.0).to(var_weight.dtype)
        return torch.where(var_weight >= self.var_threshold, var_weight, torch.zeros_like(var_weight))

    def _forward_internal(
        self,
        y_hist: Tensor,
        x_hist: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        y_hist_t, x_hist_t = self._validate_inputs(y_hist, x_hist)

        stats = compute_stats(
            y_hist=y_hist_t.detach().cpu().numpy(),
            x_hist=x_hist_t.detach().cpu().numpy(),
            max_lag_k=self.max_lag_k,
        )
        stats_t = torch.as_tensor(stats, dtype=torch.float32, device=y_hist_t.device)

        var_weight, lag_prob = self.policy(stats_t)
        var_weight = self._apply_var_threshold(var_weight)
        z_exog = reconstruct_exogenous(
            x_hist=x_hist_t,
            var_weight=var_weight,
            lag_prob=lag_prob,
        )
        y_pred = self.forecaster(y_hist_t, z_exog)
        return y_pred, var_weight, lag_prob

    def forward(self, y_hist: Tensor, x_hist: Tensor) -> Tensor:
        y_pred, _, _ = self._forward_internal(y_hist=y_hist, x_hist=x_hist)
        return y_pred

    def forward_with_intermediates(
        self,
        y_hist: Tensor,
        x_hist: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return prediction and intermediate policy outputs for training/diagnostics."""
        return self._forward_internal(y_hist=y_hist, x_hist=x_hist)
