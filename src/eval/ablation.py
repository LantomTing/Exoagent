from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.datamodule import DataModule
from src.model.exoagent_model import ExoAgentModel
from src.reconstruction.lag_reconstruct import reconstruct_exogenous
from src.stats.correlation import compute_stats
from src.train.metrics import compute_all
from src.utils.config import load_config
from src.utils.io import dump_json


@dataclass
class AblationResult:
    scenario: str
    seed: int
    metrics: dict[str, float]
    n_samples: int
    n_batches: int
    checkpoint: str | None
    exog_dim: int
    metadata: dict[str, Any] | None = None


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_checkpoint_state(
    checkpoint: str | None,
    *,
    device: torch.device,
) -> tuple[dict[str, Any] | None, dict[str, torch.Tensor] | None, str | None]:
    if checkpoint is None:
        return None, None, None

    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    loaded = torch.load(ckpt_path, map_location=device)
    if not isinstance(loaded, dict):
        raise RuntimeError(f"Invalid checkpoint format: {ckpt_path}")

    ckpt_cfg = loaded.get("model_config") if isinstance(loaded.get("model_config"), dict) else None
    state = loaded.get("model_state", loaded)
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint is missing valid state_dict: {ckpt_path}")

    return ckpt_cfg, {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}, str(ckpt_path)


def _resolve_model_config(
    cfg: Any,
    *,
    checkpoint_model_cfg: dict[str, Any] | None,
    use_checkpoint_model_cfg: bool,
    input_len: int,
    pred_len: int,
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
    }

    if use_checkpoint_model_cfg and isinstance(checkpoint_model_cfg, dict) and checkpoint_model_cfg:
        resolved["input_len"] = int(checkpoint_model_cfg.get("input_len", resolved["input_len"]))
        resolved["pred_len"] = int(checkpoint_model_cfg.get("pred_len", resolved["pred_len"]))
        resolved["max_lag_k"] = int(checkpoint_model_cfg.get("max_lag_k", resolved["max_lag_k"]))
        resolved["policy_type"] = str(checkpoint_model_cfg.get("policy_type", resolved["policy_type"]))
        resolved["policy_temperature"] = float(
            checkpoint_model_cfg.get("policy_temperature", resolved["policy_temperature"])
        )
        resolved["agent_hidden"] = int(checkpoint_model_cfg.get("agent_hidden", resolved["agent_hidden"]))
        resolved["var_threshold"] = float(checkpoint_model_cfg.get("var_threshold", resolved["var_threshold"]))
        resolved["backbone"] = str(checkpoint_model_cfg.get("backbone", resolved["backbone"]))
        resolved["forecaster_hidden"] = int(checkpoint_model_cfg.get("forecaster_hidden", resolved["forecaster_hidden"]))
        resolved["forecaster_dropout"] = float(
            checkpoint_model_cfg.get("forecaster_dropout", resolved["forecaster_dropout"])
        )

    return resolved


def _build_windows(cfg: Any, *, input_len: int, pred_len: int) -> tuple[list[str], list[list[float]], list[list[list[float]]], list[list[float]]]:
    data_cfg = DataModule.from_dict(cfg.data)
    data_cfg.setup(input_len=input_len, pred_len=pred_len)
    windows = data_cfg.build_split_windows(input_len=input_len, pred_len=pred_len)["test"]
    _, exog_df = data_cfg.target_and_exog()
    return list(exog_df.columns), windows[0], windows[1], windows[2]


def _to_tensor(x: list[list[float]] | list[list[list[float]]] | list[float], *, device: torch.device) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=device)


def _build_model(
    resolved_cfg: dict[str, Any],
    *,
    exog_dim: int,
    ckpt_state: dict[str, torch.Tensor] | None,
    device: torch.device,
) -> ExoAgentModel:
    model = ExoAgentModel(
        input_len=resolved_cfg["input_len"],
        pred_len=resolved_cfg["pred_len"],
        max_lag_k=resolved_cfg["max_lag_k"],
        policy_type=resolved_cfg["policy_type"],
        backbone=resolved_cfg["backbone"],
        agent_hidden=resolved_cfg["agent_hidden"],
        policy_temperature=resolved_cfg["policy_temperature"],
        var_threshold=resolved_cfg["var_threshold"],
        forecaster_hidden=resolved_cfg["forecaster_hidden"],
        forecaster_dropout=resolved_cfg["forecaster_dropout"],
    ).to(device)

    # We only use exogenous features to estimate shape compatibility and output projections.
    # Forward path always keeps exog_dim from data to stay consistent.
    with torch.no_grad():
        dummy_y = torch.zeros((1, resolved_cfg["input_len"]), dtype=torch.float32, device=device)
        dummy_x = torch.zeros((1, resolved_cfg["input_len"], exog_dim), dtype=torch.float32, device=device)
        model(dummy_y, dummy_x)

    if ckpt_state:
        loaded = {}
        target_state = model.state_dict()
        for key, value in ckpt_state.items():
            if key not in target_state:
                continue
            target_value = target_state[key]
            if not isinstance(target_value, torch.Tensor):
                continue
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(target_value.shape):
                loaded[key] = value

        model.load_state_dict(loaded, strict=False)

    model.eval()
    return model


def _apply_ablation(
    *,
    scenario: str,
    var_weight: torch.Tensor,
    lag_prob: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if scenario == "full":
        return var_weight, lag_prob
    if scenario == "without_agent":
        return torch.zeros_like(var_weight, device=device), torch.ones_like(lag_prob, device=device) / lag_prob.shape[-1]
    if scenario == "without_lag":
        no_lag = torch.zeros_like(lag_prob, device=device)
        no_lag[..., 0] = 1.0
        return var_weight, no_lag
    if scenario == "without_sparse":
        return torch.ones_like(var_weight, device=device), lag_prob
    raise ValueError(f"Unsupported scenario: {scenario}")


def _forward_variant(
    model: ExoAgentModel,
    *,
    y_hist: torch.Tensor,
    x_hist: torch.Tensor,
    scenario: str,
) -> torch.Tensor:
    y_hist_t = y_hist.to(torch.float32)
    x_hist_t = x_hist.to(torch.float32)
    if y_hist_t.ndim != 2 or x_hist_t.ndim != 3:
        raise RuntimeError("Inputs must be [B, T] and [B, T, N].")
    if y_hist_t.shape[1] != model.input_len or x_hist_t.shape[1] != model.input_len:
        raise RuntimeError("Input length mismatch.")

    stats = compute_stats(
        y_hist=y_hist_t.detach().cpu().numpy(),
        x_hist=x_hist_t.detach().cpu().numpy(),
        max_lag_k=model.max_lag_k,
    )
    stats_t = torch.as_tensor(stats, dtype=torch.float32, device=y_hist_t.device)
    var_weight, lag_prob = model.policy(stats_t)
    var_weight, lag_prob = _apply_ablation(
        scenario=scenario,
        var_weight=var_weight,
        lag_prob=lag_prob,
        device=y_hist_t.device,
    )
    z_exog = reconstruct_exogenous(x_hist=x_hist_t, var_weight=var_weight, lag_prob=lag_prob)
    return model.forecaster(y_hist_t, z_exog)


def _evaluate_split(
    *,
    model: ExoAgentModel,
    y_hist: torch.Tensor,
    x_hist: torch.Tensor,
    y_true: torch.Tensor,
    batch_size: int,
    scenario: str,
) -> dict[str, float]:
    if y_hist.ndim != 2 or x_hist.ndim != 3 or y_true.ndim != 2:
        raise RuntimeError("Invalid tensor dimensions.")
    if batch_size <= 0:
        raise ValueError("batch_size should > 0.")

    total = {"mse": 0.0, "mae": 0.0, "rmse": 0.0, "mape": 0.0, "smape": 0.0}
    n_samples = 0

    with torch.no_grad():
        for start in range(0, y_hist.shape[0], batch_size):
            end = min(start + batch_size, y_hist.shape[0])
            y_b = y_hist[start:end]
            x_b = x_hist[start:end]
            t_b = y_true[start:end]
            if y_b.numel() == 0:
                continue

            y_pred = _forward_variant(
                model,
                y_hist=y_b,
                x_hist=x_b,
                scenario=scenario,
            )
            if y_pred.shape != t_b.shape:
                raise RuntimeError(f"Shape mismatch: pred={tuple(y_pred.shape)} target={tuple(t_b.shape)}")
            batch_metrics = compute_all(y_true=t_b.to(y_pred.device), y_pred=y_pred)
            n = int(t_b.shape[0])
            for key, value in batch_metrics.items():
                total[key] += float(value.item()) * n
            n_samples += n

    if n_samples <= 0:
        raise RuntimeError("No valid ablation samples.")

    return {k: v / float(n_samples) for k, v in total.items()}


def run_single_seed_ablation(
    cfg: Any,
    *,
    seed: int,
    input_len: int,
    pred_len: int,
    batch_size: int,
    checkpoint: str | None,
    policy_type: str,
    policy_temperature: float,
    agent_hidden: int | None,
    forecaster_hidden: int,
    forecaster_dropout: float,
    force_cpu: bool,
    use_checkpoint_model_cfg: bool,
    scenarios: list[str] | None = None,
) -> dict[str, AblationResult]:
    _set_all_seeds(seed)
    if input_len <= 0 or pred_len <= 0:
        raise ValueError("input_len/pred_len must be > 0.")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")

    model_scenarios = scenarios or ["without_agent", "without_lag", "without_sparse"]

    device = torch.device("cpu") if (force_cpu or not torch.cuda.is_available()) else torch.device("cuda")
    variable_names, y_hist_raw, x_hist_raw, y_true_raw = _build_windows(cfg, input_len=input_len, pred_len=pred_len)
    y_hist = _to_tensor(y_hist_raw, device=device)
    x_hist = _to_tensor(x_hist_raw, device=device)
    y_true = _to_tensor(y_true_raw, device=device)

    ckpt_cfg, ckpt_state, ckpt_path = _load_checkpoint_state(checkpoint=checkpoint, device=device)
    resolved_cfg = _resolve_model_config(
        cfg,
        checkpoint_model_cfg=ckpt_cfg,
        use_checkpoint_model_cfg=use_checkpoint_model_cfg and checkpoint is not None,
        input_len=input_len,
        pred_len=pred_len,
        policy_type=policy_type,
        policy_temperature=policy_temperature,
        agent_hidden=agent_hidden,
        forecaster_hidden=forecaster_hidden,
        forecaster_dropout=forecaster_dropout,
    )

    model = _build_model(
        resolved_cfg=resolved_cfg,
        exog_dim=x_hist.shape[-1],
        ckpt_state=ckpt_state,
        device=device,
    )

    include_full_baseline = "full" in model_scenarios
    results: dict[str, AblationResult] = {}
    if include_full_baseline:
        metrics_full = _evaluate_split(
            model=model,
            y_hist=y_hist,
            x_hist=x_hist,
            y_true=y_true,
            batch_size=batch_size,
            scenario="full",
        )
        results["full"] = AblationResult(
            scenario="full",
            seed=seed,
            metrics=metrics_full,
            n_samples=int(y_hist.shape[0]),
            n_batches=math.ceil(float(y_hist.shape[0]) / batch_size),
            checkpoint=ckpt_path,
            exog_dim=int(x_hist.shape[-1]),
            metadata={"variables": variable_names, "include_full_baseline": True},
        )

    for scenario in model_scenarios:
        if scenario == "full":
            continue
        metrics = _evaluate_split(
            model=model,
            y_hist=y_hist,
            x_hist=x_hist,
            y_true=y_true,
            batch_size=batch_size,
            scenario=scenario,
        )
        results[scenario] = AblationResult(
            scenario=scenario,
            seed=seed,
            metrics=metrics,
            n_samples=int(y_hist.shape[0]),
            n_batches=math.ceil(float(y_hist.shape[0]) / batch_size),
            checkpoint=ckpt_path,
            exog_dim=int(x_hist.shape[-1]),
        )

    return results


def summarize_ablation(
    results: list[dict[str, AblationResult]],
) -> dict[str, Any]:
    if not results:
        raise ValueError("No ablation results.")

    buckets: dict[str, list[AblationResult]] = {}
    for item in results:
        for key, value in item.items():
            buckets.setdefault(key, []).append(value)

    summary: dict[str, Any] = {"seed_count": len(results), "scenarios": {}}
    for name, entries in buckets.items():
        scenario_summary: dict[str, Any] = {}
        metric_keys = entries[0].metrics.keys()
        for metric in metric_keys:
            arr = np.array([float(v.metrics[metric]) for v in entries], dtype=float)
            scenario_summary[metric] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        summary["scenarios"][name] = scenario_summary

    # Optionally report deltas against full scenario to compare degradations.
    baseline = buckets.get("full", [])
    for ablation in ("without_agent", "without_lag", "without_sparse"):
        ablation_entries = buckets.get(ablation, [])
        if not baseline or not ablation_entries or len(ablation_entries) != len(baseline):
            continue
        summary["scenarios"][f"{ablation}_vs_full"] = {}
        for metric in baseline[0].metrics:
            base_values = np.array([float(v.metrics[metric]) for v in baseline], dtype=float)
            ab_values = np.array([float(v.metrics[metric]) for v in ablation_entries], dtype=float)
            if base_values.size != ab_values.size:
                continue
            delta = ab_values - base_values
            summary["scenarios"][f"{ablation}_vs_full"][metric] = {
                "mean": float(delta.mean()),
                "std": float(delta.std(ddof=0)),
                "min": float(delta.min()),
                "max": float(delta.max()),
            }

    return summary


def run_ablation_experiment(
    cfg: Any,
    *,
    seeds: list[int],
    input_len: int,
    pred_len: int,
    batch_size: int,
    checkpoint: str | None,
    policy_type: str = "differentiable",
    policy_temperature: float = 1.0,
    agent_hidden: int | None = None,
    forecaster_hidden: int = 128,
    forecaster_dropout: float = 0.1,
    force_cpu: bool = False,
    use_checkpoint_model_cfg: bool = True,
    scenarios: list[str] | None = None,
) -> tuple[list[dict[str, AblationResult]], dict[str, Any]]:
    if not seeds:
        raise ValueError("seeds is empty.")
    if force_cpu:
        torch.set_num_threads(1)
        # Keep this flag explicit in per-seed model construction for deterministic CPU-only runs.

    all_results: list[dict[str, AblationResult]] = []
    active_scenarios = scenarios or ["without_agent", "without_lag", "without_sparse"]
    for seed in seeds:
        all_results.append(
            run_single_seed_ablation(
                cfg=cfg,
                seed=seed,
                input_len=input_len,
                pred_len=pred_len,
                batch_size=batch_size,
                checkpoint=checkpoint,
                policy_type=policy_type,
                policy_temperature=policy_temperature,
                agent_hidden=agent_hidden,
                forecaster_hidden=forecaster_hidden,
                forecaster_dropout=forecaster_dropout,
                force_cpu=force_cpu,
                use_checkpoint_model_cfg=use_checkpoint_model_cfg,
                scenarios=active_scenarios,
            )
        )

    summary = summarize_ablation(all_results)
    summary["active_scenarios"] = active_scenarios
    return all_results, summary


def save_ablation_reports(
    *,
    output_dir: str | Path,
    output_prefix: str,
    results: list[dict[str, AblationResult]],
    summary: dict[str, Any],
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"summary": summary, "results": []}
    for item in results:
        payload["results"].append({k: v.__dict__ for k, v in item.items()})

    json_path = output_dir / f"{output_prefix}ablation.json"
    dump_json(json_path, payload)
    return {"json_path": str(json_path)}


def parse_seed_arg(raw: str | None, *, fallback: int) -> list[int]:
    if raw is None:
        return [fallback]

    seeds: list[int] = []
    for token in raw.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        seeds.append(int(token))

    return seeds if seeds else [fallback]


if __name__ == "__main__":
    _cfg = load_config()
    _results, _summary = run_ablation_experiment(
        _cfg,
        seeds=[42],
        input_len=int(_cfg.model.input_len),
        pred_len=int(_cfg.model.pred_len),
        batch_size=int(_cfg.train.batch_size),
        checkpoint=None,
    )
    print(json.dumps(_summary, indent=2))
