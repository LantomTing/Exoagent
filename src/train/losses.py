from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_tensor_pair(y_pred: torch.Tensor, y_true: torch.Tensor, *, name: str) -> None:
    if not torch.is_tensor(y_pred) or not torch.is_tensor(y_true):
        raise TypeError(f"{name}: y_pred and y_true must be torch tensors.")
    if y_pred.shape != y_true.shape:
        raise ValueError(
            f"{name}: shape mismatch, y_pred={tuple(y_pred.shape)} y_true={tuple(y_true.shape)}"
        )
    if not torch.isfinite(y_pred).all():
        raise ValueError(f"{name}: y_pred contains NaN/Inf.")
    if not torch.isfinite(y_true).all():
        raise ValueError(f"{name}: y_true contains NaN/Inf.")


def _ensure_finite(t: torch.Tensor, *, name: str) -> None:
    if not torch.is_tensor(t):
        raise TypeError(f"{name}: expected torch.Tensor, got {type(t).__name__}.")
    if not torch.isfinite(t).all():
        raise ValueError(f"{name}: contains NaN/Inf.")


def _zeros_like(reference: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), device=reference.device, dtype=reference.dtype)


def mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """
    MSE loss: mean squared error.
    """
    _ensure_tensor_pair(y_pred, y_true, name="mse_loss")
    return F.mse_loss(y_pred, y_true)


def l1_sparsity_loss(var_weight: torch.Tensor) -> torch.Tensor:
    """
    L1 regularization on variable weights, matching Step12 definition:
      L_l1 = mean(|var_weight|)
    """
    _ensure_finite(var_weight, name="var_weight")
    if var_weight.ndim < 1:
        raise ValueError(f"var_weight: expected at least 1D tensor, got {var_weight.ndim}D.")
    return var_weight.abs().mean()


def lag_entropy_loss(lag_prob: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """
    Entropy regularization on lag distributions:
      L_entropy = mean(H(lag_prob))
    """
    _ensure_finite(lag_prob, name="lag_prob")
    if lag_prob.ndim < 1:
        raise ValueError(f"lag_prob: expected at least 1D tensor, got {lag_prob.ndim}D.")
    if lag_prob.shape[-1] < 1:
        raise ValueError(f"lag_prob: last dim must be >=1, got {lag_prob.shape[-1]}")

    probs = torch.clamp(lag_prob, min=eps, max=1.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    entropy = -(probs * torch.log(probs)).sum(dim=-1)
    return entropy.mean()


@dataclass
class LossConfig:
    lambda_l1: float = 1e-3
    lambda_entropy: float = 1e-3
    use_pred: bool = True
    use_l1: bool = True
    use_entropy: bool = True


def compute_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    *,
    var_weight: torch.Tensor | None = None,
    lag_prob: torch.Tensor | None = None,
    lambda_l1: float = 1e-3,
    lambda_entropy: float = 1e-3,
    enable_pred: bool = True,
    enable_l1: bool = True,
    enable_entropy: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Compose total loss for Step 12.

    L = L_pred + lambda_l1 * L_l1 + lambda_entropy * L_entropy
    """
    _ensure_tensor_pair(y_pred, y_true, name="compute_loss")
    if lambda_l1 < 0:
        raise ValueError(f"lambda_l1 must be >= 0, got {lambda_l1}")
    if lambda_entropy < 0:
        raise ValueError(f"lambda_entropy must be >= 0, got {lambda_entropy}")

    losses: Dict[str, torch.Tensor] = {}
    zero = _zeros_like(y_pred)

    l_pred = mse_loss(y_pred, y_true) if enable_pred else zero
    losses["pred"] = l_pred

    total = l_pred if enable_pred else zero

    if enable_l1:
        if var_weight is None:
            raise ValueError("var_weight is required when enable_l1=True")
        l_l1 = l1_sparsity_loss(var_weight)
        losses["l1"] = l_l1
        total = total + float(lambda_l1) * l_l1
    else:
        losses["l1"] = zero

    if enable_entropy:
        if lag_prob is None:
            raise ValueError("lag_prob is required when enable_entropy=True")
        l_entropy = lag_entropy_loss(lag_prob)
        losses["entropy"] = l_entropy
        total = total + float(lambda_entropy) * l_entropy
    else:
        losses["entropy"] = zero

    losses["total"] = total
    return losses


class ExoAgentLoss(nn.Module):
    """
    Lightweight, switchable Step12 loss wrapper.
    """

    def __init__(
        self,
        *,
        lambda_l1: float = 1e-3,
        lambda_entropy: float = 1e-3,
        enable_pred: bool = True,
        enable_l1: bool = True,
        enable_entropy: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = LossConfig(
            lambda_l1=float(lambda_l1),
            lambda_entropy=float(lambda_entropy),
            use_pred=bool(enable_pred),
            use_l1=bool(enable_l1),
            use_entropy=bool(enable_entropy),
        )

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        *,
        var_weight: torch.Tensor | None = None,
        lag_prob: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        loss_map = compute_loss(
            y_pred,
            y_true,
            var_weight=var_weight,
            lag_prob=lag_prob,
            lambda_l1=self.cfg.lambda_l1,
            lambda_entropy=self.cfg.lambda_entropy,
            enable_pred=self.cfg.use_pred,
            enable_l1=self.cfg.use_l1,
            enable_entropy=self.cfg.use_entropy,
        )
        return loss_map["total"], loss_map
