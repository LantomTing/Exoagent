from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def _to_tensor_3d(data: Any) -> Tensor:
    tensor = torch.as_tensor(data, dtype=torch.float32)
    if tensor.ndim != 3:
        raise ValueError(f"x_hist must be 3D [B, T, N], got ndim={tensor.ndim}, shape={tuple(tensor.shape)}")
    return tensor


def reconstruct_exogenous(
    x_hist: Tensor | list | Any,
    var_weight: Tensor | list | Any,
    lag_prob: Tensor | list | Any,
) -> Tensor:
    """
    Reconstruct exogenous feature sequence by lag aggregation and variable gating.

    Inputs:
      x_hist:   Tensor [B, T, N]
      var_weight: Tensor [B, N], values in [0, 1]
      lag_prob: Tensor [B, N, K+1], each row sum to 1

    Output:
      z_exog: Tensor [B, T, N]
    """
    x = _to_tensor_3d(x_hist)
    vw = torch.as_tensor(var_weight, dtype=torch.float32)
    lp = torch.as_tensor(lag_prob, dtype=torch.float32)

    if vw.ndim != 2:
        raise ValueError(f"var_weight must be 2D [B, N], got shape={tuple(vw.shape)}")
    if lp.ndim != 3:
        raise ValueError(f"lag_prob must be 3D [B, N, K+1], got shape={tuple(lp.shape)}")

    if x.shape[0] == 0:
        raise ValueError("x_hist batch size must be > 0.")
    if x.shape[2] == 0:
        raise ValueError("x_hist variable count must be > 0.")

    if x.shape[0] != vw.shape[0] or x.shape[2] != vw.shape[1]:
        raise ValueError(
            "var_weight shape must match x_hist first two dims: "
            f"got x_hist={tuple(x.shape)} and var_weight={tuple(vw.shape)}"
        )
    if x.shape[0] != lp.shape[0] or x.shape[2] != lp.shape[1]:
        raise ValueError(
            "lag_prob shape must match x_hist first and second dims: "
            f"got x_hist={tuple(x.shape)} and lag_prob={tuple(lp.shape)}"
        )

    if not torch.isfinite(x).all():
        raise ValueError("x_hist must be finite (no NaN/Inf).")
    if not torch.isfinite(vw).all():
        raise ValueError("var_weight must be finite (no NaN/Inf).")
    if not torch.isfinite(lp).all():
        raise ValueError("lag_prob must be finite (no NaN/Inf).")

    if (vw.min() < 0.0).any() or (vw.max() > 1.0).any():
        raise ValueError(
            f"var_weight must be in [0,1], got min={vw.min().item()}, max={vw.max().item()}"
        )

    lp_sum = lp.sum(-1)
    if not torch.allclose(lp_sum, torch.ones_like(lp_sum), atol=1e-4, rtol=1e-4):
        raise ValueError("Each lag_prob row must sum to 1 along lag dimension.")

    b, t, n = x.shape
    k_plus_1 = lp.shape[-1]

    lagged_list: list[Tensor] = []
    for lag in range(k_plus_1):
        if lag == 0:
            shifted = x
        else:
            shifted = x.new_zeros((b, t, n))
            if lag < t:
                shifted[:, lag:, :] = x[:, : t - lag, :]
        lagged_list.append(shifted)

    x_lagged = torch.stack(lagged_list, dim=-1)  # [B, T, N, K+1]
    x_lag_mix = (x_lagged * lp.unsqueeze(1)).sum(-1)  # [B, T, N]
    z_exog = x_lag_mix * vw.unsqueeze(1)
    return z_exog
