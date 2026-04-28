from __future__ import annotations

from abc import ABC, abstractmethod
from torch import Tensor
import torch.nn as nn


class ForecasterBase(nn.Module, ABC):
    """
    Unified forecaster interface.

    Input:
        y_hist: Tensor [B, T]
        z_exog: Tensor [B, T, N]

    Output:
        y_pred: Tensor [B, H]
    """

    def __init__(self, input_len: int, pred_len: int) -> None:
        super().__init__()
        self.input_len = int(input_len)
        self.pred_len = int(pred_len)

    @abstractmethod
    def forward(self, y_hist: Tensor, z_exog: Tensor) -> Tensor:
        raise NotImplementedError
