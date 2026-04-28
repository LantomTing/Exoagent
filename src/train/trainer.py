from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import Tensor
from torch.cuda.amp import GradScaler, autocast

from src.model.exoagent_model import ExoAgentModel
from src.train.losses import ExoAgentLoss
from src.train.metrics import compute_all


@dataclass
class TrainerConfig:
    epochs: int
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float | None = None
    early_stop_patience: int = 10
    use_amp: bool = False


@dataclass
class LossConfig:
    use_pred: bool = True
    use_l1: bool = True
    use_entropy: bool = True
    lambda_l1: float = 1e-3
    lambda_entropy: float = 1e-3


def _to_tensor_batch(
    batch: tuple[Sequence[Sequence[float]], Sequence[Sequence[Sequence[float]]], Sequence[Sequence[float]]],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    y_hist, x_hist, y_true = batch
    y_t = torch.tensor(y_hist, dtype=torch.float32, device=device)
    x_t = torch.tensor(x_hist, dtype=torch.float32, device=device)
    y_true_t = torch.tensor(y_true, dtype=torch.float32, device=device)
    return y_t, x_t, y_true_t


def _empty_batch_metric() -> dict[str, float]:
    return {
        "loss_total": 0.0,
        "loss_pred": 0.0,
        "loss_l1": 0.0,
        "loss_entropy": 0.0,
        "mae": 0.0,
        "mse": 0.0,
        "rmse": 0.0,
        "mape": 0.0,
        "smape": 0.0,
        "count": 0,
    }


def _accumulate(avg: dict[str, float], batch: dict[str, float], count: int) -> None:
    for key in avg:
        if key == "count":
            continue
        avg[key] += float(batch[key]) * count


def _finalize(acc: dict[str, float]) -> dict[str, float]:
    count = max(int(acc["count"]), 1)
    return {k: (v / count if k != "count" else float(v)) for k, v in acc.items()}


class _EarlyStopper:
    def __init__(self, patience: int) -> None:
        if patience <= 0:
            raise ValueError("patience must be > 0")
        self.patience = int(patience)
        self.best: float | None = None
        self.bad_count = 0
        self.should_stop = False

    def step(self, metric: float) -> bool:
        if self.best is None:
            self.best = metric
            self.bad_count = 0
            return True
        if metric < self.best:
            self.best = metric
            self.bad_count = 0
            return True
        self.bad_count += 1
        if self.bad_count >= self.patience:
            self.should_stop = True
        return False


class ExoAgentTrainer:
    """Step13 trainer: train, val, ckpt, early stopping by val_MAE."""

    def __init__(
        self,
        model: ExoAgentModel,
        *,
        device: torch.device,
        cfg: TrainerConfig,
        loss_cfg: LossConfig,
        checkpoint_dir: str | Path,
        logger: Callable[[str], None] | None = None,
        use_amp: bool = False,
        model_config: dict | None = None,
    ) -> None:
        if cfg.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {cfg.epochs}")
        if cfg.early_stop_patience <= 0:
            raise ValueError(
                f"early_stop_patience must be > 0, got {cfg.early_stop_patience}"
            )
        self.device = device
        self.model = model.to(device)
        self.cfg = cfg
        self.loss_cfg = loss_cfg
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.criterion = ExoAgentLoss(
            lambda_l1=loss_cfg.lambda_l1,
            lambda_entropy=loss_cfg.lambda_entropy,
            enable_pred=loss_cfg.use_pred,
            enable_l1=loss_cfg.use_l1,
            enable_entropy=loss_cfg.use_entropy,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
        )
        self.use_amp = bool(use_amp and self.device.type == "cuda")
        self.scaler = GradScaler(enabled=self.use_amp)
        self.logger = logger if logger is not None else print
        self.model_config = model_config

    def _log(self, message: str) -> None:
        self.logger(message)

    def _run_one_epoch(
        self,
        dataloader: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[Sequence[float]]], Sequence[Sequence[float]]]],
        is_train: bool = False,
    ) -> dict[str, float]:
        if is_train:
            self.model.train()
        else:
            self.model.eval()

        accum = _empty_batch_metric()
        with torch.set_grad_enabled(is_train):
            for batch in dataloader:
                y_hist_t, x_hist_t, y_true_t = _to_tensor_batch(batch, self.device)
                if y_hist_t.numel() == 0 or x_hist_t.numel() == 0 or y_true_t.numel() == 0:
                    continue

                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)

                with autocast(enabled=self.use_amp):
                    y_pred, var_weight, lag_prob = self.model.forward_with_intermediates(
                        y_hist_t, x_hist_t
                    )
                    if y_pred.shape != y_true_t.shape:
                        raise RuntimeError(
                            f"Shape mismatch y_pred={tuple(y_pred.shape)} y_true={tuple(y_true_t.shape)}"
                        )
                    total_loss, loss_map = self.criterion(
                        y_pred=y_pred,
                        y_true=y_true_t,
                        var_weight=var_weight,
                        lag_prob=lag_prob,
                    )
                if is_train:
                    if self.use_amp:
                        self.scaler.scale(total_loss).backward()
                    else:
                        total_loss.backward()
                    if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                        if self.use_amp:
                            self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=float(self.cfg.grad_clip)
                        )
                    if self.use_amp:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()

                batch_size = int(y_pred.shape[0])
                metrics_all = compute_all(y_true_t, y_pred)
                batch_stats = {
                    "loss_total": float(total_loss.item()),
                    "loss_pred": float(loss_map["pred"].item()),
                    "loss_l1": float(loss_map["l1"].item()),
                    "loss_entropy": float(loss_map["entropy"].item()),
                    "mae": float(metrics_all["mae"].item()),
                    "mse": float(metrics_all["mse"].item()),
                    "rmse": float(metrics_all["rmse"].item()),
                    "mape": float(metrics_all["mape"].item()),
                    "smape": float(metrics_all["smape"].item()),
                    "count": batch_size,
                }
                _accumulate(accum, batch_stats, batch_size)
                accum["count"] += batch_size

        return _finalize(accum)

    def train(
        self,
        train_loader: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[Sequence[float]]], Sequence[Sequence[float]]]],
        val_loader: Sequence[tuple[Sequence[Sequence[float]], Sequence[Sequence[Sequence[float]]], Sequence[Sequence[float]]]],
    ) -> dict[str, object]:
        if not train_loader:
            raise RuntimeError("train_loader is empty.")
        if not val_loader:
            raise RuntimeError("val_loader is empty, cannot run Step13 with early stopping.")

        early_stopper = _EarlyStopper(patience=self.cfg.early_stop_patience)
        best_epoch = 0
        best_mae = float("inf")
        best_state_path = self.checkpoint_dir / "best.pt"

        for epoch in range(1, self.cfg.epochs + 1):
            train_metrics = self._run_one_epoch(train_loader, is_train=True)
            val_metrics = self._run_one_epoch(val_loader, is_train=False)

            val_mae = float(val_metrics["mae"])
            improved = early_stopper.step(val_mae)
            if improved:
                best_epoch = epoch
                best_mae = val_mae
                ckpt = {
                    "epoch": epoch,
                    "model_state": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "best_val_mae": best_mae,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "config": self.cfg.__dict__,
                    "loss_config": self.loss_cfg.__dict__,
                    "model_config": self.model_config,
                }
                torch.save(ckpt, best_state_path)
                self._log(f"step13_checkpoint_saved epoch={epoch} val_mae={val_mae:.6f} path={best_state_path}")
            self._log(
                "step13_epoch={:03d} train_loss={:.6f} val_loss={:.6f} "
                "val_mae={:.6f} val_mse={:.6f}".format(
                    epoch,
                    float(train_metrics["loss_total"]),
                    float(val_metrics["loss_total"]),
                    val_mae,
                    float(val_metrics["mse"]),
                )
            )
            self._log(
                f"step13_bad_epochs={early_stopper.bad_count} patience={early_stopper.patience}"
            )
            if early_stopper.should_stop:
                self._log(
                    f"step13_early_stop_triggered epoch={epoch} best_epoch={best_epoch} best_val_mae={best_mae:.6f}"
                )
                break

        loaded = torch.load(best_state_path, map_location=self.device)
        self.model.load_state_dict(loaded["model_state"])
        return {
            "epochs_run": epoch if "epoch" in locals() else 0,
            "best_epoch": best_epoch,
            "best_val_mae": best_mae,
            "early_stopped": early_stopper.should_stop,
            "checkpoint_path": str(best_state_path),
            "train_last_metrics": train_metrics if train_loader else _empty_batch_metric(),
            "val_last_metrics": val_metrics if val_loader else _empty_batch_metric(),
        }
