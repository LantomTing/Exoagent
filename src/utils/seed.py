from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SeedState:
    seed: int
    deterministic: bool
    cuda_available: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool


def set_global_seed(seed: int, deterministic: bool = True) -> SeedState:
    """
    Set random seeds for python, numpy, and torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    # Benchmark can break strict reproducibility when deterministic=True.
    torch.backends.cudnn.benchmark = not deterministic

    return SeedState(
        seed=seed,
        deterministic=deterministic,
        cuda_available=torch.cuda.is_available(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
    )


def pick_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def amp_enabled(device: torch.device, enabled_in_config: bool) -> bool:
    return bool(enabled_in_config and device.type == "cuda")
