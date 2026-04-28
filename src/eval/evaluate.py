from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datamodule import DataModule
from src.model.exoagent_model import ExoAgentModel
from src.train.metrics import compute_all
from src.utils.config import load_config
from src.utils.io import dump_importance_csv, dump_json, dump_lag_distribution_csv, dump_metrics_csv


@dataclass
class EvalOutput:
    metrics: dict[str, float]
    n_samples: int
    n_batches: int
    checkpoint: str | None
    split: str = "test"
    interpretability: "InterpretabilityOutput | None" = None


@dataclass
class InterpretabilityOutput:
    variable_names: list[str]
    global_var_importance: list[float]
    global_lag_distribution: list[list[float]]
    n_samples: int
    n_batches: int

    @property
    def n_variables(self) -> int:
        return len(self.variable_names)

    @property
    def n_lags(self) -> int:
        return len(self.global_lag_distribution[0]) if self.global_lag_distribution else 0


def _to_tensor_batch(
    batch: tuple[list[list[float]], list[list[list[float]]], list[list[float]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y_hist, x_hist, y_true = batch
    return (
        torch.tensor(y_hist, dtype=torch.float32, device=device),
        torch.tensor(x_hist, dtype=torch.float32, device=device),
        torch.tensor(y_true, dtype=torch.float32, device=device),
    )


def _accumulate_metrics(target: dict[str, float], batch: dict[str, float], count: int) -> None:
    for key in target:
        if key == "count":
            continue
        target[key] += batch[key] * count


def _finalize_metrics(total: dict[str, float], count: int) -> dict[str, float]:
    safe_count = max(int(count), 1)
    return {k: (v / safe_count) for k, v in total.items() if k != "count"}


def _finalize_interpretability(
    total_var: torch.Tensor,
    total_lag: torch.Tensor,
    sample_count: int,
) -> tuple[list[float], list[list[float]]]:
    if sample_count <= 0:
        raise RuntimeError("No samples available for interpretability summary.")

    var_numpy = (total_var / float(sample_count)).detach().cpu().numpy().tolist()
    lag_numpy = (total_lag / float(sample_count)).detach().cpu().numpy().tolist()
    # Keep lag distributions explicitly normalized as probabilities for robust CSV checks.
    for idx, row in enumerate(lag_numpy):
        row_sum = sum(row)
        if row_sum > 0:
            lag_numpy[idx] = [v / row_sum for v in row]
    return var_numpy, lag_numpy


def _assert_row_stochastic(matrix: list[list[float]], *, tol: float = 1e-5) -> None:
    for row in matrix:
        if row:
            row_sum = sum(row)
            if row_sum <= 0:
                continue
            if not (1.0 - tol <= row_sum <= 1.0 + tol):
                raise RuntimeError(
                    f"lag distribution row normalization check failed: row_sum={row_sum:.8f}"
                )


def _resolve_model_config(
    cfg: Any,
    *,
    checkpoint_model_cfg: dict | None,
    use_checkpoint_model_cfg: bool,
    checkpoint_state: Any | None = None,
    input_len: int,
    pred_len: int,
    batch_size: int,
    policy_type: str,
    policy_temperature: float,
    agent_hidden: int | None,
    forecaster_hidden: int,
    forecaster_dropout: float,
) -> dict[str, Any]:
    resolved = {
        "input_len": int(input_len),
        "pred_len": int(pred_len),
        "max_lag_k": int(cfg.model.max_lag_k),
        "policy_type": policy_type,
        "policy_temperature": float(policy_temperature),
        "agent_hidden": int(agent_hidden) if agent_hidden is not None else int(cfg.model.agent_hidden),
        "var_threshold": float(cfg.model.var_threshold),
        "backbone": str(cfg.model.backbone),
        "forecaster_hidden": int(forecaster_hidden),
        "forecaster_dropout": float(forecaster_dropout),
        "batch_size": int(batch_size),
    }

    if use_checkpoint_model_cfg and isinstance(checkpoint_model_cfg, dict) and checkpoint_model_cfg:
        resolved.update(
            {
                "input_len": int(checkpoint_model_cfg.get("input_len", resolved["input_len"])),
                "pred_len": int(checkpoint_model_cfg.get("pred_len", resolved["pred_len"])),
                "max_lag_k": int(checkpoint_model_cfg.get("max_lag_k", resolved["max_lag_k"])),
                "policy_type": str(checkpoint_model_cfg.get("policy_type", resolved["policy_type"])),
                "policy_temperature": float(checkpoint_model_cfg.get("policy_temperature", resolved["policy_temperature"])),
                "agent_hidden": int(
                    checkpoint_model_cfg.get("agent_hidden", resolved["agent_hidden"])
                ),
                "var_threshold": float(checkpoint_model_cfg.get("var_threshold", resolved["var_threshold"])),
                "backbone": str(checkpoint_model_cfg.get("backbone", resolved["backbone"])),
                "forecaster_hidden": int(
                    checkpoint_model_cfg.get("forecaster_hidden", resolved["forecaster_hidden"])
                ),
                "forecaster_dropout": float(
                    checkpoint_model_cfg.get("forecaster_dropout", resolved["forecaster_dropout"])
                ),
            }
        )
    elif use_checkpoint_model_cfg and isinstance(checkpoint_state, dict):
        var_head = checkpoint_state.get("policy.var_head.weight")
        if torch.is_tensor(var_head) and var_head.ndim == 2 and var_head.shape[1] > 0:
            resolved["agent_hidden"] = int(var_head.shape[1])
    return resolved


def evaluate_test_set(
    *,
    cfg: Any,
    input_len: int,
    pred_len: int,
    batch_size: int,
    checkpoint: str | None = None,
    policy_type: str = "differentiable",
    policy_temperature: float = 1.0,
    agent_hidden: int | None = None,
    forecaster_hidden: int = 128,
    forecaster_dropout: float = 0.1,
    force_cpu: bool = False,
    export_interpretability: bool = False,
    use_checkpoint_model_cfg: bool = True,
) -> EvalOutput:
    if input_len <= 0 or pred_len <= 0:
        raise ValueError("input_len and pred_len must be > 0.")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0 when provided.")

    device = torch.device("cuda") if torch.cuda.is_available() and not force_cpu else torch.device("cpu")

    ckpt_model_cfg: dict[str, Any] | None = None
    ckpt_state: Any = None
    loaded_checkpoint = None
    if checkpoint:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        loaded = torch.load(ckpt_path, map_location=device)
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Invalid checkpoint format: {ckpt_path}")

        ckpt_model_cfg = loaded.get("model_config") if isinstance(loaded.get("model_config"), dict) else None
        ckpt_state = loaded.get("model_state", loaded)
        loaded_checkpoint = str(ckpt_path)

    resolved = _resolve_model_config(
        cfg,
        checkpoint_model_cfg=ckpt_model_cfg,
        use_checkpoint_model_cfg=bool(use_checkpoint_model_cfg and checkpoint is not None),
        checkpoint_state=ckpt_state,
        input_len=input_len,
        pred_len=pred_len,
        batch_size=batch_size,
        policy_type=policy_type,
        policy_temperature=policy_temperature,
        agent_hidden=agent_hidden,
        forecaster_hidden=forecaster_hidden,
        forecaster_dropout=forecaster_dropout,
    )

    data_cfg = DataModule.from_dict(cfg.data)
    data_cfg.setup(input_len=resolved["input_len"], pred_len=resolved["pred_len"])
    _, exog_df = data_cfg.target_and_exog()
    variable_names = list(exog_df.columns)
    test_loader = data_cfg.test_dataloader(
        batch_size=resolved["batch_size"],
        input_len=resolved["input_len"],
        pred_len=resolved["pred_len"],
    )
    if not test_loader:
        raise RuntimeError("No test batches available. Please check data split or window configuration.")

    model = ExoAgentModel(
        input_len=resolved["input_len"],
        pred_len=resolved["pred_len"],
        max_lag_k=resolved["max_lag_k"],
        policy_type=resolved["policy_type"],
        backbone=resolved["backbone"],
        agent_hidden=resolved["agent_hidden"],
        policy_temperature=resolved["policy_temperature"],
        var_threshold=resolved["var_threshold"],
        forecaster_hidden=resolved["forecaster_hidden"],
        forecaster_dropout=resolved["forecaster_dropout"],
    ).to(device)

    if ckpt_state is not None:
        try:
            model.load_state_dict(ckpt_state)
        except RuntimeError as exc:
            detail = (
                "Checkpoint shape mismatch while loading model weights. "
                "This usually means the current evaluation model config does not match the checkpoint config "
                "(for example model.agent_hidden or max_lag_k)."
            )
            ckpt_desc = f"checkpoint={loaded_checkpoint}"
            if ckpt_model_cfg:
                desc_body = ", ".join(f"{k}={v}" for k, v in ckpt_model_cfg.items())
                ckpt_desc += f", checkpoint_model_cfg={{{desc_body}}}"
            raise RuntimeError(detail + " " + ckpt_desc) from exc

    model.eval()

    total = {
        "mse": 0.0,
        "mae": 0.0,
        "rmse": 0.0,
        "mape": 0.0,
        "smape": 0.0,
        "count": 0,
    }

    total_var_weight: torch.Tensor | None = None
    total_lag_prob: torch.Tensor | None = None
    interpret_batch_samples = 0

    with torch.no_grad():
        for batch in test_loader:
            y_hist_t, x_hist_t, y_true_t = _to_tensor_batch(batch, device)
            if y_hist_t.numel() == 0 or x_hist_t.numel() == 0 or y_true_t.numel() == 0:
                continue

            if export_interpretability:
                y_pred, var_weight, lag_prob = model.forward_with_intermediates(y_hist_t, x_hist_t)
            else:
                y_pred = model(y_hist_t, x_hist_t)

            if y_pred.shape != y_true_t.shape:
                raise RuntimeError(
                    f"Shape mismatch y_pred={tuple(y_pred.shape)} y_true={tuple(y_true_t.shape)}"
                )

            batch_metric = compute_all(y_true_t, y_pred)
            n = int(y_pred.shape[0])
            _accumulate_metrics(total, {k: float(v.item()) for k, v in batch_metric.items()}, n)
            total["count"] += n

            if export_interpretability:
                if var_weight.shape[1] != len(variable_names):
                    raise RuntimeError(
                        f"Variable count mismatch: model returned {var_weight.shape[1]} but dataset has {len(variable_names)}."
                    )
                if total_var_weight is None:
                    total_var_weight = torch.zeros_like(var_weight[0])
                if total_lag_prob is None:
                    total_lag_prob = torch.zeros_like(lag_prob[0])
                total_var_weight += var_weight.sum(dim=0)
                total_lag_prob += lag_prob.sum(dim=0)
                interpret_batch_samples += n

    if total["count"] == 0:
        raise RuntimeError("No valid test samples processed during evaluation.")

    metrics = _finalize_metrics(total, int(total["count"]))
    interpretability = None
    if export_interpretability:
        if total_var_weight is None or total_lag_prob is None:
            raise RuntimeError("Interpretability requested but no intermediate tensors were accumulated.")
        global_var_importance, global_lag_distribution = _finalize_interpretability(
            total_var_weight,
            total_lag_prob,
            interpret_batch_samples,
        )
        _assert_row_stochastic(global_lag_distribution)
        interpretability = InterpretabilityOutput(
            variable_names=variable_names,
            global_var_importance=global_var_importance,
            global_lag_distribution=global_lag_distribution,
            n_samples=interpret_batch_samples,
            n_batches=len(test_loader),
        )

    for metric_name, metric_value in metrics.items():
        if not torch.isfinite(torch.tensor(metric_value)).all():
            raise RuntimeError(f"Non-finite metric produced: {metric_name}={metric_value}")

    return EvalOutput(
        metrics=metrics,
        n_samples=int(total["count"]),
        n_batches=len(test_loader),
        checkpoint=loaded_checkpoint,
        split="test",
        interpretability=interpretability,
    )


def save_evaluation_reports(
    output_dir: str | Path,
    output_prefix: str,
    eval_result: EvalOutput,
) -> dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_path = output_path / f"{output_prefix}metrics.json"
    csv_path = output_path / f"{output_prefix}metrics.csv"

    report = dict(eval_result.metrics)
    report.update(
        {
            "n_samples": eval_result.n_samples,
            "n_batches": eval_result.n_batches,
            "checkpoint": eval_result.checkpoint,
            "split": eval_result.split,
        }
    )
    dump_json(json_path, report)

    payload = dict(eval_result.metrics)
    payload["n_samples"] = eval_result.n_samples
    payload["n_batches"] = eval_result.n_batches
    if eval_result.checkpoint is not None:
        payload["checkpoint"] = eval_result.checkpoint
    payload["split"] = eval_result.split
    dump_metrics_csv(csv_path, payload)

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def save_interpretability_reports(
    output_dir: str | Path,
    output_prefix: str,
    interpretability: InterpretabilityOutput,
) -> dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    importance_path = output_path / f"{output_prefix}importance.csv"
    lag_path = output_path / f"{output_prefix}lag_distribution.csv"

    dump_importance_csv(
        path=importance_path,
        variables=interpretability.variable_names,
        importances=interpretability.global_var_importance,
    )
    dump_lag_distribution_csv(
        path=lag_path,
        variables=interpretability.variable_names,
        lag_distribution=interpretability.global_lag_distribution,
    )

    return {
        "importance_csv": str(importance_path),
        "lag_distribution_csv": str(lag_path),
    }


if __name__ == "__main__":
    cfg = load_config()
    out = evaluate_test_set(
        cfg=cfg,
        input_len=int(cfg.model.input_len),
        pred_len=int(cfg.model.pred_len),
        batch_size=int(cfg.train.batch_size),
    )
    saved = save_evaluation_reports("artifacts", "", out)
    print(json.dumps({"status": "ok", **saved, **out.metrics}, ensure_ascii=False, indent=2))
