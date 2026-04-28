from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.parameter import UninitializedParameter

from src.data.datamodule import DataModule
from src.model.exoagent_model import ExoAgentModel
from src.train.metrics import compute_all
from src.utils.config import load_config
from src.utils.io import dump_json


@dataclass
class RobustnessResult:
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
        resolved["forecaster_hidden"] = int(
            checkpoint_model_cfg.get("forecaster_hidden", resolved["forecaster_hidden"])
        )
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


def _to_tensor(x: list[list[float]] | list[list[list[float]]], *, device: torch.device) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.float32, device=device)


def _apply_noise_to_exog(
    x_hist: torch.Tensor,
    *,
    seed: int,
    noise_ratio: float,
    noise_std: float,
) -> torch.Tensor:
    if x_hist.ndim != 3:
        raise ValueError(f"x_hist must be 3D, got {tuple(x_hist.shape)}")
    if noise_ratio <= 0:
        return x_hist
    if noise_ratio > 1:
        raise ValueError(f"noise_ratio should be in [0,1], got {noise_ratio}")
    if noise_std < 0:
        raise ValueError(f"noise_std should be >=0, got {noise_std}")

    _, _, n_var = x_hist.shape
    n_noise = max(1, int(math.ceil(n_var * float(noise_ratio))))
    if n_noise <= 0:
        return x_hist

    rng = torch.Generator(device=x_hist.device).manual_seed(seed)
    idx = torch.randperm(n_var, generator=rng, device=x_hist.device)[:n_noise]
    out = x_hist.clone()
    out[:, :, idx] = out[:, :, idx] + torch.randn(out[:, :, idx].shape, generator=rng, device=x_hist.device) * float(
        noise_std
    )
    return out


def _apply_spurious_variables(
    x_hist: torch.Tensor,
    *,
    seed: int,
    max_lag_k: int,
    spurious_ratio: float,
    spurious_noise_std: float,
) -> torch.Tensor:
    if x_hist.ndim != 3:
        raise ValueError(f"x_hist must be 3D, got {tuple(x_hist.shape)}")
    if spurious_ratio <= 0:
        return x_hist
    if spurious_ratio > 1:
        raise ValueError(f"spurious_ratio should be in [0,1], got {spurious_ratio}")
    if spurious_noise_std < 0:
        raise ValueError(f"spurious_noise_std should be >=0, got {spurious_noise_std}")

    batch, seq_len, n_var = x_hist.shape
    n_spur = int(math.ceil(n_var * float(spurious_ratio)))
    if n_spur <= 0:
        return x_hist

    rng = torch.Generator(device=x_hist.device).manual_seed(seed)
    source = torch.randint(0, n_var, (n_spur,), generator=rng, device=x_hist.device)
    lag = torch.randint(0, max(1, int(max_lag_k)), (n_spur,), generator=rng, device=x_hist.device)
    amp = 0.5 + torch.rand(n_spur, generator=rng, device=x_hist.device)

    spurious_parts: list[torch.Tensor] = []
    for i in range(n_spur):
        src_idx = int(source[i].item())
        src_series = x_hist[:, :, src_idx]
        shift = int(lag[i].item())
        if shift == 0:
            shifted = src_series
        else:
            shifted = torch.zeros_like(src_series)
            shifted[:, shift:] = src_series[:, :-shift]
            shifted[:, :shift] = src_series[:, :1]

        noise = torch.randn((batch, seq_len), generator=rng, device=x_hist.device) * float(spurious_noise_std)
        spurious = shifted * float(amp[i].item()) + noise
        spurious_parts.append(spurious.unsqueeze(-1))

    return torch.cat([x_hist] + spurious_parts, dim=-1)


def _rebuild_forecaster_if_needed(model: ExoAgentModel, *, required_exog_dim: int) -> None:
    forecaster = model.forecaster
    first = forecaster._encoder[0]
    required_in_features = (1 + required_exog_dim) * forecaster.input_len

    current_in = (
        int(first.weight.shape[1])
        if isinstance(first.weight, torch.Tensor)
        and not isinstance(first.weight, UninitializedParameter)
        and first.weight.ndim == 2
        else None
    )
    if current_in is not None and current_in == required_in_features:
        return

    relu_layer = forecaster._encoder[1] if len(forecaster._encoder) > 1 else torch.nn.ReLU()
    dropout_layer = forecaster._encoder[2] if len(forecaster._encoder) > 2 else torch.nn.Identity()
    forecaster._encoder = torch.nn.Sequential(
        torch.nn.LazyLinear(first.out_features),
        relu_layer,
        dropout_layer,
    )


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

    _rebuild_forecaster_if_needed(model=model, required_exog_dim=exog_dim)

    # Warmup forward initializes LazyLinear parameters before reading state_dict shapes.
    with torch.no_grad():
        dummy_y = torch.zeros((1, resolved_cfg["input_len"]), dtype=torch.float32, device=device)
        dummy_x = torch.zeros((1, resolved_cfg["input_len"], exog_dim), dtype=torch.float32, device=device)
        model(dummy_y, dummy_x)

    if ckpt_state:
        target_state = model.state_dict()
        required_in_features = (1 + exog_dim) * resolved_cfg["input_len"]
        filtered: dict[str, torch.Tensor] = {}
        for key, value in ckpt_state.items():
            if key not in target_state:
                continue
            if key.startswith("forecaster._encoder.0."):
                if key.endswith("weight"):
                    if value.ndim != 2 or value.shape[1] != required_in_features:
                        continue
                elif key.endswith("bias"):
                    if value.ndim != 1 or value.shape[0] != target_state[key].shape[0]:
                        continue
                else:
                    continue
                filtered[key] = value
                continue
            target_value = target_state[key]
            if not isinstance(target_value, torch.Tensor):
                continue
            try:
                if tuple(target_value.shape) == tuple(value.shape):
                    filtered[key] = value
            except RuntimeError:
                # Skip uninitialized params in case any still exist.
                continue
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if missing or unexpected:
            # non-empty mismatches are tolerated in robustness spurious-input mode.
            pass

    model.eval()
    return model


def _evaluate_split(
    model: ExoAgentModel,
    *,
    y_hist: torch.Tensor,
    x_hist: torch.Tensor,
    y_true: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    if y_hist.ndim != 2 or x_hist.ndim != 3 or y_true.ndim != 2:
        raise RuntimeError("Invalid input tensor dimensions.")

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

            y_pred = model(y_b.to(device), x_b.to(device))
            if y_pred.shape != t_b.shape:
                raise RuntimeError(
                    f"Shape mismatch: pred={tuple(y_pred.shape)} truth={tuple(t_b.shape)}"
                )
            batch_metrics = compute_all(y_true=t_b.to(device), y_pred=y_pred)
            n = int(t_b.shape[0])
            for key, value in batch_metrics.items():
                total[key] += float(value.item()) * n
            n_samples += n

    if n_samples <= 0:
        raise RuntimeError("No valid robustness samples.")

    return {k: v / float(n_samples) for k, v in total.items()}


def run_single_seed_robustness(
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
    noise_ratio: float,
    noise_std: float,
    spurious_ratio: float,
    spurious_noise_std: float,
) -> dict[str, RobustnessResult]:
    _set_all_seeds(seed)
    if input_len <= 0 or pred_len <= 0:
        raise ValueError("input_len/pred_len must be > 0.")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")

    device = torch.device("cpu") if force_cpu or not torch.cuda.is_available() else torch.device("cuda")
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

    # Clean
    clean_model = _build_model(
        resolved_cfg=resolved_cfg,
        exog_dim=x_hist.shape[-1],
        ckpt_state=ckpt_state,
        device=device,
    )
    clean_metrics = _evaluate_split(
        clean_model,
        y_hist=y_hist,
        x_hist=x_hist,
        y_true=y_true,
        batch_size=batch_size,
        device=device,
    )
    clean_result = RobustnessResult(
        scenario="clean",
        seed=seed,
        metrics=clean_metrics,
        n_samples=int(y_hist.shape[0]),
        n_batches=math.ceil(float(y_hist.shape[0]) / batch_size),
        checkpoint=ckpt_path,
        exog_dim=int(x_hist.shape[-1]),
        metadata={"noise_ratio": noise_ratio, "spurious_ratio": spurious_ratio, "variables": variable_names},
    )

    # Noise
    x_noise = _apply_noise_to_exog(x_hist, seed=seed, noise_ratio=noise_ratio, noise_std=noise_std)
    noise_model = _build_model(
        resolved_cfg=resolved_cfg,
        exog_dim=x_noise.shape[-1],
        ckpt_state=ckpt_state,
        device=device,
    )
    noise_metrics = _evaluate_split(
        noise_model,
        y_hist=y_hist,
        x_hist=x_noise,
        y_true=y_true,
        batch_size=batch_size,
        device=device,
    )
    noise_result = RobustnessResult(
        scenario="noise",
        seed=seed,
        metrics=noise_metrics,
        n_samples=int(y_hist.shape[0]),
        n_batches=math.ceil(float(y_hist.shape[0]) / batch_size),
        checkpoint=ckpt_path,
        exog_dim=int(x_noise.shape[-1]),
    )

    # Spurious variables
    x_spurious = _apply_spurious_variables(
        x_hist,
        seed=seed + 991,
        max_lag_k=int(resolved_cfg["max_lag_k"]),
        spurious_ratio=spurious_ratio,
        spurious_noise_std=spurious_noise_std,
    )
    spurious_model = _build_model(
        resolved_cfg=resolved_cfg,
        exog_dim=x_spurious.shape[-1],
        ckpt_state=ckpt_state,
        device=device,
    )
    spurious_metrics = _evaluate_split(
        spurious_model,
        y_hist=y_hist,
        x_hist=x_spurious,
        y_true=y_true,
        batch_size=batch_size,
        device=device,
    )
    spurious_result = RobustnessResult(
        scenario="spurious",
        seed=seed,
        metrics=spurious_metrics,
        n_samples=int(y_hist.shape[0]),
        n_batches=math.ceil(float(y_hist.shape[0]) / batch_size),
        checkpoint=ckpt_path,
        exog_dim=int(x_spurious.shape[-1]),
    )

    return {
        "clean": clean_result,
        "noise": noise_result,
        "spurious": spurious_result,
    }


def summarize_robustness(
    results: list[dict[str, RobustnessResult]],
) -> dict[str, Any]:
    if not results:
        raise ValueError("No robustness results.")

    buckets: dict[str, list[RobustnessResult]] = {"clean": [], "noise": [], "spurious": []}
    for item in results:
        for key, value in item.items():
            buckets.setdefault(key, []).append(value)

    summary: dict[str, Any] = {"seed_count": len(results), "scenarios": {}}
    for name, entries in buckets.items():
        if not entries:
            continue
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

    # Delta against clean baseline.
    clean_entries = buckets.get("clean", [])
    for noisy_name in ("noise", "spurious"):
        noisy_entries = buckets.get(noisy_name, [])
        if not clean_entries or not noisy_entries:
            continue
        summary["scenarios"][f"{noisy_name}_vs_clean"] = {}
        for metric in clean_entries[0].metrics:
            clean_values = np.array([float(v.metrics[metric]) for v in clean_entries], dtype=float)
            noisy_values = np.array([float(v.metrics[metric]) for v in noisy_entries], dtype=float)
            if clean_values.size != noisy_values.size:
                continue
            delta = noisy_values - clean_values
            summary["scenarios"][f"{noisy_name}_vs_clean"][metric] = {
                "mean": float(delta.mean()),
                "std": float(delta.std(ddof=0)),
                "min": float(delta.min()),
                "max": float(delta.max()),
            }

    return summary


def run_robustness_experiment(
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
    noise_ratio: float = 0.2,
    noise_std: float = 0.3,
    spurious_ratio: float = 0.3,
    spurious_noise_std: float = 0.3,
) -> tuple[list[dict[str, RobustnessResult]], dict[str, Any]]:
    if not seeds:
        raise ValueError("seeds is empty.")

    all_results: list[dict[str, RobustnessResult]] = []
    for seed in seeds:
        all_results.append(
            run_single_seed_robustness(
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
                noise_ratio=noise_ratio,
                noise_std=noise_std,
                spurious_ratio=spurious_ratio,
                spurious_noise_std=spurious_noise_std,
            )
        )

    summary = summarize_robustness(all_results)
    return all_results, summary


def save_robustness_reports(
    *,
    output_dir: str | Path,
    output_prefix: str,
    results: list[dict[str, RobustnessResult]],
    summary: dict[str, Any],
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"summary": summary, "results": []}
    for item in results:
        payload["results"].append({k: v.__dict__ for k, v in item.items()})
    json_path = output_dir / f"{output_prefix}robustness.json"
    dump_json(json_path, payload)
    return {"json_path": str(json_path)}


def parse_seed_arg(raw: str | None, *, fallback: int) -> list[int]:
    if raw is None:
        return [fallback]
    candidates = [item.strip() for item in raw.replace(";", ",").split(",")]
    seeds: list[int] = []
    for token in candidates:
        if not token:
            continue
        seeds.append(int(token))
    return seeds if seeds else [fallback]


if __name__ == "__main__":
    _cfg = load_config()
    _results, _summary = run_robustness_experiment(
        _cfg,
        seeds=[42],
        input_len=int(_cfg.model.input_len),
        pred_len=int(_cfg.model.pred_len),
        batch_size=int(_cfg.train.batch_size),
        checkpoint=None,
    )
    print(_summary["seed_count"])
