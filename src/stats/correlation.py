from __future__ import annotations

from typing import Any

import numpy as np


def _to_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    return arr


def _to_3d_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr.shape}")
    return arr


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation between two 1D vectors with NaN-safe handling."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape for Pearson correlation")

    valid = (~np.isnan(x)) & (~np.isnan(y))
    if valid.sum() < 2:
        return 0.0

    x_v = x[valid]
    y_v = y[valid]

    x_mean = x_v.mean()
    y_mean = y_v.mean()
    x_centered = x_v - x_mean
    y_centered = y_v - y_mean

    denom = np.sqrt((x_centered**2).sum() * (y_centered**2).sum())
    if denom <= 0:
        return 0.0

    return float((x_centered * y_centered).sum() / denom)


def _lag_pairs(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Pair y_t with x_{t-lag} across the full horizon.
    - lag=0: aligned same time
    - lag>0: x uses earlier times.
    """
    if lag < 0:
        raise ValueError("lag must be non-negative")

    if lag == 0:
        return y, x

    if lag >= y.shape[0]:
        return np.array([]), np.array([])

    return y[lag:], x[:-lag]


def compute_stats(
    y_hist: list[list[float]] | np.ndarray,
    x_hist: list[list[list[float]]] | np.ndarray,
    *,
    max_lag_k: int,
) -> list[list[float]]:
    """
    Compute [B, N, K+2] statistics.

    Output layout per sample and exogenous feature:
      [corr, lag_corr_0, lag_corr_1, ... , lag_corr_K]
    where corr is the no-shift baseline Pearson correlation.
    """
    if max_lag_k < 0:
        raise ValueError("max_lag_k must be >= 0")

    y = _to_array(y_hist)
    x = _to_3d_array(x_hist)

    if y.shape[0] != x.shape[0] or y.shape[1] != x.shape[1]:
        raise ValueError(
            "y_hist and x_hist must share batch and time dims: "
            f"got y{y.shape}, x{x.shape}"
        )

    b, t, n = x.shape
    out = np.zeros((b, n, max_lag_k + 2), dtype=float)

    for bi in range(b):
        y_b = y[bi]
        for ni in range(n):
            x_b = x[bi, :, ni]
            baseline = _pearson_corr(y_b, x_b)
            out[bi, ni, 0] = baseline

            for lag in range(max_lag_k + 1):
                y_pair, x_pair = _lag_pairs(y_b, x_b, lag)
                if y_pair.size == 0:
                    corr = 0.0
                else:
                    corr = _pearson_corr(y_pair, x_pair)
                out[bi, ni, lag + 1] = corr

    return out.tolist()


def compute_stats_array(
    y_hist: list[list[float]] | np.ndarray,
    x_hist: list[list[list[float]]] | np.ndarray,
    *,
    max_lag_k: int,
) -> np.ndarray:
    """Typed wrapper returning numpy array directly."""
    return np.asarray(compute_stats(y_hist=y_hist, x_hist=x_hist, max_lag_k=max_lag_k), dtype=float)
