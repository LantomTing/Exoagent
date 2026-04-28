from __future__ import annotations

from typing import Dict

import torch


def _validate_inputs(y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
    if not torch.is_tensor(y_true) or not torch.is_tensor(y_pred):
        raise TypeError("y_true and y_pred must be torch tensors.")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={tuple(y_true.shape)} y_pred={tuple(y_pred.shape)}")
    if y_true.numel() == 0:
        raise ValueError("y_true cannot be empty.")
    if not torch.isfinite(y_true).all():
        raise ValueError("y_true contains NaN/Inf.")
    if not torch.isfinite(y_pred).all():
        raise ValueError("y_pred contains NaN/Inf.")


def mse(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Mean Squared Error.
    """
    _validate_inputs(y_true, y_pred)
    return torch.mean((y_pred - y_true) ** 2)


def mae(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Mean Absolute Error.
    """
    _validate_inputs(y_true, y_pred)
    return torch.mean(torch.abs(y_pred - y_true))


def rmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Root Mean Squared Error.
    """
    return torch.sqrt(mse(y_true, y_pred))


def mape(y_true: torch.Tensor, y_pred: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """
    Mean Absolute Percentage Error.
    """
    _validate_inputs(y_true, y_pred)
    denom = torch.clamp(torch.abs(y_true), min=float(eps))
    return torch.mean(torch.abs(y_pred - y_true) / denom)


def smape(y_true: torch.Tensor, y_pred: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """
    Symmetric MAPE.
    """
    _validate_inputs(y_true, y_pred)
    denom = torch.clamp(torch.abs(y_true) + torch.abs(y_pred), min=float(eps))
    return torch.mean(2.0 * torch.abs(y_pred - y_true) / denom)


def compute_all(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """
    Compute Step12 required metrics.
    """
    return {
        "mse": mse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred, eps=eps),
        "smape": smape(y_true, y_pred, eps=eps),
    }
