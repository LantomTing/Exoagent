from __future__ import annotations

from typing import Callable, Dict, Type

import torch.nn as nn

from .base import ForecasterBase


_FORECASTER_REGISTRY: Dict[str, Type[ForecasterBase]] = {}


def register_backbone(name: str, forecaster_cls: Type[ForecasterBase]) -> Type[ForecasterBase]:
    """
    Register a forecaster class by model name.
    """
    key = str(name).lower().strip()
    _FORECASTER_REGISTRY[key] = forecaster_cls
    return forecaster_cls


def get_forecaster(name: str) -> Type[ForecasterBase]:
    key = str(name).lower().strip()
    if key not in _FORECASTER_REGISTRY:
        raise KeyError(f"Unknown forecaster backbone '{name}'. Known: {list(_FORECASTER_REGISTRY)}")
    return _FORECASTER_REGISTRY[key]


def create_forecaster(
    name: str,
    *,
    input_len: int,
    pred_len: int,
    **kwargs,
) -> ForecasterBase:
    cls = get_forecaster(name)
    return cls(input_len=input_len, pred_len=pred_len, **kwargs)


def available_backbones() -> list[str]:
    return sorted(_FORECASTER_REGISTRY.keys())


def _register_defaults() -> None:
    from .patchtst_adapter import PatchTSTForecaster

    register_backbone("patchtst", PatchTSTForecaster)


_register_defaults()
