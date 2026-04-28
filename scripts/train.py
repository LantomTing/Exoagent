from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datamodule import DataModule
from src.utils.config import config_to_yaml, load_config
from src.utils.logger import setup_logger
from src.utils.seed import amp_enabled, pick_device, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ExoAgent runtime init smoke entry (Step 3 / Step 4)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to base config file.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Dotlist override, e.g. --set train.batch_size=16",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print runtime summary only (without full config dump).",
    )
    parser.add_argument(
        "--step4-dry-run",
        action="store_true",
        help="Run Step 4 data alignment/cleaning smoke using current data config.",
    )
    parser.add_argument(
        "--step5-dry-run",
        action="store_true",
        help="Run Step 5 split/window smoke using current data config.",
    )
    parser.add_argument(
        "--step6-dry-run",
        action="store_true",
        help="Run Step 6 statistics smoke using current data/model config.",
    )
    parser.add_argument(
        "--step7-dry-run",
        action="store_true",
        help="Run Step 7 policy abstraction smoke using current data/model config.",
    )
    parser.add_argument(
        "--step8-dry-run",
        action="store_true",
        help="Run Step 8 differentiable policy dry-run with synthetic stats.",
    )
    parser.add_argument(
        "--step8-batch",
        type=int,
        default=64,
        help="Batch size for Step 8 synthetic stats.",
    )
    parser.add_argument(
        "--step8-vars",
        type=int,
        default=6,
        help="Variable count for Step 8 synthetic stats.",
    )
    parser.add_argument(
        "--step8-seed",
        type=int,
        default=None,
        help="Seed for synthetic stats in Step 8.",
    )
    parser.add_argument(
        "--step9-dry-run",
        action="store_true",
        help="Run Step 9 lag reconstruction smoke using policy outputs.",
    )
    parser.add_argument(
        "--step10-dry-run",
        action="store_true",
        help="Run Step 10 forecaster registry/adapter smoke (create model by name).",
    )
    parser.add_argument(
        "--step11-dry-run",
        action="store_true",
        help="Run Step 11 end-to-end forward smoke using ExoAgentModel.",
    )
    parser.add_argument(
        "--step12-dry-run",
        action="store_true",
        help="Run Step 12 loss/metrics smoke using fixed synthetic tensors.",
    )
    parser.add_argument(
        "--step12-disable-l1",
        action="store_true",
        help="Disable L1 regularization in Step12 smoke.",
    )
    parser.add_argument(
        "--step12-disable-entropy",
        action="store_true",
        help="Disable lag entropy regularization in Step12 smoke.",
    )
    parser.add_argument(
        "--step13-train",
        action="store_true",
        help="Run Step13 training loop with early stopping and checkpoint.",
    )
    parser.add_argument(
        "--step14-train",
        action="store_true",
        help="Run Step14 training loop with AMP + OOM batch fallback.",
    )
    parser.add_argument(
        "--step13-epochs",
        type=int,
        default=None,
        help="Override cfg.train.epochs for Step13 smoke.",
    )
    parser.add_argument(
        "--step13-checkpoint-dir",
        type=str,
        default="artifacts/checkpoints/step13",
        help="Directory to save Step13 checkpoint files.",
    )
    parser.add_argument(
        "--step12-lambda-l1",
        type=float,
        default=None,
        help="Lambda for Step12 L1 regularization (defaults to cfg.train.lambda_l1).",
    )
    parser.add_argument(
        "--step12-lambda-entropy",
        type=float,
        default=None,
        help="Lambda for Step12 entropy regularization (defaults to cfg.train.lambda_entropy).",
    )
    parser.add_argument(
        "--step12-disable-pred",
        action="store_true",
        help="Disable prediction loss term in Step12 smoke.",
    )
    parser.add_argument(
        "--forecaster-hidden",
        type=int,
        default=128,
        help="Hidden size for Step 10 patchtst adapter.",
    )
    parser.add_argument(
        "--forecaster-dropout",
        type=float,
        default=0.1,
        help="Dropout for Step 10 patchtst adapter.",
    )
    parser.add_argument(
        "--policy-type",
        choices=("differentiable", "llm"),
        default=None,
        help="Policy implementation for smoke/check commands: differentiable or llm. If omitted, use model config.",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=None,
        help="Temperature for mock LLMPolicy softmax. If omitted, use model config.",
    )
    parser.add_argument(
        "--step19-dry-run",
        action="store_true",
        help="Run Step 19 LLM mock switch smoke and exit.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=96,
        help="Step 5 window input length.",
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=24,
        help="Step 5 forecast horizon length.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional window batch size.",
    )
    return parser.parse_args()


def _runtime_fingerprint() -> dict[str, float]:
    """Produce deterministic scalar fingerprints for reproducibility checks."""
    py_value = float(np.random.rand())
    torch_value = float(torch.rand(1).item())
    return {
        "numpy_rand": round(py_value, 8),
        "torch_rand": round(torch_value, 8),
    }


def _is_oom_error(error: BaseException) -> bool:
    message = str(error).lower()
    return (
        isinstance(error, torch.cuda.OutOfMemoryError)
        or "out of memory" in message
        or "cuda out of memory" in message
    )


def _build_dataloaders(
    cfg: object, batch_size: int, input_len: int, pred_len: int
) -> tuple[list[tuple], list[tuple]]:
    data_cfg = DataModule.from_dict(cfg.data)
    data_cfg.setup(input_len=input_len, pred_len=pred_len)
    train_loader = data_cfg.train_dataloader(
        batch_size=batch_size,
        input_len=input_len,
        pred_len=pred_len,
    )
    val_loader = data_cfg.val_dataloader(
        batch_size=batch_size,
        input_len=input_len,
        pred_len=pred_len,
    )
    return train_loader, val_loader


def _resolve_policy_settings(
    cfg: object, cli_policy_type: str | None, cli_policy_temperature: float | None
) -> tuple[str, float]:
    """
    Resolve policy settings for smoke/eval-style commands.
    Priority:
      1) CLI override
      2) model.use_llm_policy flag
      3) model.policy_type + model.policy_temperature
      4) safe defaults
    """
    model_cfg = getattr(cfg, "model", cfg)
    use_llm = bool(getattr(model_cfg, "use_llm_policy", False))
    default_policy_type = str(
        getattr(model_cfg, "policy_type", "differentiable")
    ).lower().strip()
    if use_llm:
        default_policy_type = "llm"
    default_policy_type = "differentiable" if default_policy_type != "llm" else "llm"

    policy_type = (cli_policy_type or default_policy_type).strip().lower()
    if policy_type not in {"differentiable", "llm"}:
        raise ValueError(f"Unsupported policy_type '{policy_type}'. Expected differentiable/llm.")
    policy_temperature = float(
        cli_policy_temperature
        if cli_policy_temperature is not None
        else getattr(model_cfg, "policy_temperature", 1.0)
    )
    return policy_type, policy_temperature


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.overrides)

    output_dir = cfg.runtime.output_dir
    logger = setup_logger(output_dir=output_dir, logger_name="exoagent", level=logging.INFO)

    seed_state = set_global_seed(int(cfg.exp.seed), deterministic=True)
    device = pick_device(prefer_cuda=True)
    use_amp = amp_enabled(device=device, enabled_in_config=bool(cfg.train.amp))
    fp = _runtime_fingerprint()

    logger.info("Runtime initialized for Step 3.")
    logger.info("Python executable: %s", sys.executable)
    logger.info("Device: %s", device)
    logger.info("AMP enabled: %s", use_amp)
    logger.info("Seed: %s", seed_state.seed)
    logger.info("Deterministic: %s", seed_state.deterministic)
    logger.info("cudnn.deterministic: %s", seed_state.cudnn_deterministic)
    logger.info("cudnn.benchmark: %s", seed_state.cudnn_benchmark)
    logger.info("Fingerprint: %s", fp)

    print("=== Runtime Summary ===")
    print(f"python_executable: {sys.executable}")
    print(f"device: {device}")
    print(f"amp_enabled: {use_amp}")
    print(f"seed: {seed_state.seed}")
    print(f"deterministic: {seed_state.deterministic}")
    print(f"cudnn_deterministic: {seed_state.cudnn_deterministic}")
    print(f"cudnn_benchmark: {seed_state.cudnn_benchmark}")
    print(f"numpy_rand: {fp['numpy_rand']}")
    print(f"torch_rand: {fp['torch_rand']}")

    if not args.summary_only:
        print("\n=== Effective Config ===")
        print(config_to_yaml(cfg))

    resolved_policy_type, resolved_policy_temperature = _resolve_policy_settings(
        cfg=cfg,
        cli_policy_type=args.policy_type,
        cli_policy_temperature=args.policy_temperature,
    )

    if args.step4_dry_run:
        data_cfg = DataModule.from_dict(cfg.data)
        df = data_cfg.load()
        print("\n=== Step 4 DataFrame Head ===")
        print(df.head())
        print(data_cfg.summary_text())
        print(f"aligned_shape: {df.shape}")

    if args.step5_dry_run:
        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        for name in ("train", "val", "test"):
            y_hist, x_hist, y_true = windows[name]
            exog_dim = len(x_hist[0][0]) if x_hist else 0
            print(
                f"step5_split={name} y_hist_shape=({len(y_hist)}, {args.input_len}) "
                f"x_hist_shape=({len(x_hist)}, {args.input_len}, {exog_dim}) "
                f"y_true_shape=({len(y_true)}, {args.pred_len})"
            )

        train_loader = data_cfg.train_dataloader(
            batch_size=args.batch_size,
            input_len=args.input_len,
            pred_len=args.pred_len,
        )
        if train_loader:
            first = train_loader[0]
            print(
                "step5_train_batch0_shapes="
                f"({len(first[0])}, {len(first[0][0])}, {len(first[1][0])}, {len(first[1][0][0])}), "
                f"({len(first[2])}, {len(first[2][0])})"
            )

    if args.step6_dry_run:
        from src.stats.correlation import compute_stats

        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        max_lag_k = int(cfg.model.max_lag_k)
        for name in ("train", "val", "test"):
            y_hist, x_hist, _ = windows[name]
            if not y_hist or not x_hist:
                print(f"step6_split={name} has no windows")
                continue
            stats = compute_stats(y_hist=y_hist, x_hist=x_hist, max_lag_k=max_lag_k)
            b = len(stats)
            n = len(stats[0]) if b > 0 else 0
            k2 = len(stats[0][0]) if b > 0 and n > 0 else 0
            print(
                f"step6_split={name} stats_shape=({b}, {n}, {k2}) "
                f"max_lag_k={max_lag_k} "
            )
    if args.step7_dry_run:
        from src.stats.correlation import compute_stats
        from src.agent.differentiable_policy import DifferentiablePolicy
        from src.agent.llm_policy import LLMPolicy

        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        split_name = "train"
        y_hist, x_hist, _ = windows[split_name]
        if not y_hist or not x_hist:
            raise RuntimeError("No train windows available for step7-dry-run.")

        stats = compute_stats(y_hist=y_hist, x_hist=x_hist, max_lag_k=int(cfg.model.max_lag_k))
        stats_t = torch.tensor(stats, dtype=torch.float32)
        if resolved_policy_type == "llm":
            policy = LLMPolicy(
                max_lag_k=int(cfg.model.max_lag_k),
                temperature=resolved_policy_temperature,
            )
        else:
            policy = DifferentiablePolicy(
                max_lag_k=int(cfg.model.max_lag_k),
                hidden_dim=int(cfg.model.agent_hidden),
            )

        var_weight, lag_prob = policy(stats_t)
        if var_weight.dim() != 2:
            raise RuntimeError(f"var_weight invalid dim: {tuple(var_weight.shape)}")
        if lag_prob.dim() != 3:
            raise RuntimeError(f"lag_prob invalid dim: {tuple(lag_prob.shape)}")
        lag_sums = lag_prob.sum(-1)
        split_shape = var_weight.shape
        print(
            f"step7_policy={resolved_policy_type} split={split_name} "
            f"stats_shape=({len(stats)}, {len(stats[0])}, {len(stats[0][0])}) "
            f"var_weight_shape=({split_shape[0]}, {split_shape[1]}) "
            f"lag_prob_shape=({lag_prob.shape[0]}, {lag_prob.shape[1]}, {lag_prob.shape[2]}) "
            f"lag_prob_sum_minmax=({lag_sums.min().item():.6f},{lag_sums.max().item():.6f})"
        )
    if args.step8_dry_run:
        from src.agent.differentiable_policy import DifferentiablePolicy

        torch.manual_seed(args.step8_seed or int(cfg.exp.seed))
        step8_stats = torch.randn(
            args.step8_batch,
            args.step8_vars,
            int(cfg.model.max_lag_k) + 2,
            dtype=torch.float32,
        )
        policy = DifferentiablePolicy(
            max_lag_k=int(cfg.model.max_lag_k),
            hidden_dim=int(cfg.model.agent_hidden),
        )
        var_weight, lag_prob = policy(step8_stats)
        lag_sums = lag_prob.sum(-1)
        var_min = var_weight.min().item()
        var_max = var_weight.max().item()
        valid_range = bool((0.0 <= var_min <= 1.0) and (0.0 <= var_max <= 1.0))
        print(
            f"step8_policy=differentiable "
            f"stats_shape={tuple(step8_stats.shape)} "
            f"var_weight_shape={tuple(var_weight.shape)} "
            f"lag_prob_shape={tuple(lag_prob.shape)} "
            f"var_weight_min={var_min:.6f} "
            f"var_weight_max={var_max:.6f} "
            f"var_weight_valid_range={valid_range} "
            f"lag_prob_sum_minmax=({lag_sums.min().item():.6f},{lag_sums.max().item():.6f})"
        )
    if args.step9_dry_run:
        from src.reconstruction.lag_reconstruct import reconstruct_exogenous
        from src.agent.differentiable_policy import DifferentiablePolicy
        from src.agent.llm_policy import LLMPolicy
        from src.stats.correlation import compute_stats

        # Manual smoke check with tiny deterministic input:
        x_manual = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]],
            dtype=torch.float32,
        )
        vw_manual = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
        lp_manual = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
        z_manual = reconstruct_exogenous(x_hist=x_manual, var_weight=vw_manual, lag_prob=lp_manual)
        expected_manual = torch.tensor(
            [[[1.0, 0.0], [3.0, 1.0], [5.0, 2.0]]],
            dtype=torch.float32,
        )
        manual_err = float((z_manual - expected_manual).abs().max().item())
        print(
            f"step9_manual_check max_abs_err={manual_err:.8f} "
            f"z_exog_shape=({tuple(z_manual.shape)})"
        )

        if manual_err > 1e-6:
            raise RuntimeError("step9 manual smoke check failed.")

        # Full path smoke on training split.
        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        split_name = "train"
        y_hist, x_hist, _ = windows[split_name]
        if not x_hist:
            raise RuntimeError("No train windows available for step9-dry-run.")

        max_lag_k = int(cfg.model.max_lag_k)
        if resolved_policy_type == "llm":
            policy = LLMPolicy(
                max_lag_k=max_lag_k,
                temperature=resolved_policy_temperature,
            )
        else:
            policy = DifferentiablePolicy(
                max_lag_k=max_lag_k,
                hidden_dim=int(cfg.model.agent_hidden),
            )

        stats = compute_stats(y_hist=y_hist, x_hist=x_hist, max_lag_k=max_lag_k)
        stats_t = torch.tensor(stats, dtype=torch.float32)
        var_weight, lag_prob = policy(stats_t)
        z_exog = reconstruct_exogenous(x_hist=torch.tensor(x_hist, dtype=torch.float32), var_weight=var_weight, lag_prob=lag_prob)
        print(
            f"step9_split={split_name} z_exog_shape=({z_exog.shape[0]}, {z_exog.shape[1]}, {z_exog.shape[2]}) "
            f"policy={resolved_policy_type} "
            f"stats_shape=({stats_t.shape[0]}, {stats_t.shape[1]}, {stats_t.shape[2]}) "
            f"var_weight_shape=({var_weight.shape[0]}, {var_weight.shape[1]}) "
            f"lag_prob_shape=({lag_prob.shape[0]}, {lag_prob.shape[1]}, {lag_prob.shape[2]}) "
            f"z_exog_minmax=({z_exog.min().item():.6f},{z_exog.max().item():.6f})"
        )
    if args.step10_dry_run:
        from src.forecaster.registry import available_backbones, create_forecaster
        from src.forecaster.base import ForecasterBase
        from src.stats.correlation import compute_stats
        from src.agent.differentiable_policy import DifferentiablePolicy

        all_backbones = available_backbones()
        print(f"step10_backbones={all_backbones}")
        if "patchtst" not in all_backbones:
            raise RuntimeError("patchtst backbone not registered.")

        forecaster = create_forecaster(
            "patchtst",
            input_len=args.input_len,
            pred_len=args.pred_len,
            hidden_dim=args.forecaster_hidden,
            dropout=args.forecaster_dropout,
        )
        if not isinstance(forecaster, ForecasterBase):
            raise RuntimeError("create_forecaster returned invalid type.")

        # Manual deterministic smoke
        y_manual = torch.linspace(-1.0, 1.0, steps=args.input_len).unsqueeze(0)
        z_manual = torch.zeros((1, args.input_len, 2), dtype=torch.float32)
        y_manual_pred = forecaster(y_manual, z_manual)
        print(
            f"step10_manual_forecaster pred_shape=({y_manual_pred.shape[0]}, {y_manual_pred.shape[1]}) "
            f"forecast_name=patchtst"
        )

        if y_manual_pred.shape != (1, args.pred_len):
            raise RuntimeError("Step10 manual smoke: forecaster output shape mismatch.")

        # Full split smoke
        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        split_name = "train"
        y_hist, x_hist, y_true = windows[split_name]
        if not y_hist or not x_hist:
            raise RuntimeError("No train windows available for step10-dry-run.")
        if len(y_true) == 0:
            raise RuntimeError("No train targets available for step10-dry-run.")

        max_lag_k = int(cfg.model.max_lag_k)
        policy = DifferentiablePolicy(
            max_lag_k=max_lag_k,
            hidden_dim=int(cfg.model.agent_hidden),
        )
        stats = compute_stats(y_hist=y_hist, x_hist=x_hist, max_lag_k=max_lag_k)
        stats_t = torch.tensor(stats, dtype=torch.float32)
        var_weight, lag_prob = policy(stats_t)
        from src.reconstruction.lag_reconstruct import reconstruct_exogenous

        z_exog = reconstruct_exogenous(
            x_hist=torch.tensor(x_hist, dtype=torch.float32),
            var_weight=var_weight,
            lag_prob=lag_prob,
        )
        y_hist_t = torch.tensor(y_hist, dtype=torch.float32)
        forecaster_full = create_forecaster(
            "patchtst",
            input_len=args.input_len,
            pred_len=args.pred_len,
            hidden_dim=args.forecaster_hidden,
            dropout=args.forecaster_dropout,
        )
        y_pred = forecaster_full(y_hist_t, z_exog)
        print(
            f"step10_split={split_name} "
            f"stats_shape=({stats_t.shape[0]}, {stats_t.shape[1]}, {stats_t.shape[2]}) "
            f"z_exog_shape=({z_exog.shape[0]}, {z_exog.shape[1]}, {z_exog.shape[2]}) "
            f"y_pred_shape=({y_pred.shape[0]}, {y_pred.shape[1]}) "
            f"y_true_shape=({len(y_true)}, {len(y_true[0])}) "
            f"registry_contains_patchtst={'patchtst' in all_backbones}"
        )
    if args.step11_dry_run:
        from src.model.exoagent_model import ExoAgentModel
        from src.stats.correlation import compute_stats
        from src.reconstruction.lag_reconstruct import reconstruct_exogenous

        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        split_name = "train"
        y_hist, x_hist, y_true = windows[split_name]
        if not y_hist or not x_hist:
            raise RuntimeError("No train windows available for step11-dry-run.")
        if not y_true:
            raise RuntimeError("No train targets available for step11-dry-run.")

        y_hist_t = torch.tensor(y_hist, dtype=torch.float32)
        x_hist_t = torch.tensor(x_hist, dtype=torch.float32)

        model = ExoAgentModel(
            input_len=args.input_len,
            pred_len=args.pred_len,
            max_lag_k=int(cfg.model.max_lag_k),
            policy_type=resolved_policy_type,
            backbone=cfg.model.backbone,
            agent_hidden=int(cfg.model.agent_hidden),
            policy_temperature=resolved_policy_temperature,
            var_threshold=float(cfg.model.var_threshold),
            forecaster_hidden=args.forecaster_hidden,
            forecaster_dropout=args.forecaster_dropout,
        )
        y_pred = model(y_hist_t, x_hist_t)
        b, h = y_pred.shape
        print(
            f"step11_split={split_name} "
            f"batch={b} input_len={args.input_len} pred_len={args.pred_len} "
            f"y_pred_shape=({b}, {h}) y_true_shape=({len(y_true)}, {len(y_true[0])}) "
            f"policy={resolved_policy_type} backbone={cfg.model.backbone}"
        )

        # Also verify intermediate tensor shapes via a single full forward path sample.
        one_batch = y_hist_t[: args.batch_size or len(y_hist_t)]
        x_batch = x_hist_t[: args.batch_size or len(y_hist_t)]
        stats = compute_stats(
            y_hist=one_batch.detach().numpy(),
            x_hist=x_batch.detach().numpy(),
            max_lag_k=int(cfg.model.max_lag_k),
        )
        stats_t = torch.tensor(stats, dtype=torch.float32)
        var_weight, lag_prob = model.policy(stats_t)

        z_exog = reconstruct_exogenous(
            x_hist=x_batch,
            var_weight=var_weight,
            lag_prob=lag_prob,
        )
        print(
            f"step11_intermediate={split_name} "
            f"stats_shape=({stats_t.shape[0]}, {stats_t.shape[1]}, {stats_t.shape[2]}) "
            f"var_weight_shape=({var_weight.shape[0]}, {var_weight.shape[1]}) "
            f"lag_prob_shape=({lag_prob.shape[0]}, {lag_prob.shape[1]}, {lag_prob.shape[2]}) "
            f"z_exog_shape=({z_exog.shape[0]}, {z_exog.shape[1]}, {z_exog.shape[2]})"
        )
    if args.step19_dry_run:
        from src.model.exoagent_model import ExoAgentModel

        data_cfg = DataModule.from_dict(cfg.data)
        data_cfg.setup(input_len=args.input_len, pred_len=args.pred_len)
        windows = data_cfg.build_split_windows(input_len=args.input_len, pred_len=args.pred_len)
        y_hist, x_hist, _ = windows["train"]
        if not y_hist or not x_hist:
            raise RuntimeError("No train windows available for step19-dry-run.")

        y_hist_t = torch.tensor(y_hist, dtype=torch.float32)
        x_hist_t = torch.tensor(x_hist, dtype=torch.float32)
        model = ExoAgentModel(
            input_len=args.input_len,
            pred_len=args.pred_len,
            max_lag_k=int(cfg.model.max_lag_k),
            policy_type=resolved_policy_type,
            backbone=cfg.model.backbone,
            agent_hidden=int(cfg.model.agent_hidden),
            policy_temperature=resolved_policy_temperature,
            var_threshold=float(cfg.model.var_threshold),
            forecaster_hidden=args.forecaster_hidden,
            forecaster_dropout=args.forecaster_dropout,
        )
        model.eval()
        with torch.no_grad():
            y_pred = model(y_hist_t[:1], x_hist_t[:1])
        print(
            "step19_smoke "
            f"resolved_policy_type={resolved_policy_type} "
            f"policy_class={type(model.policy).__name__} "
            f"y_pred_shape=({y_pred.shape[0]}, {y_pred.shape[1]})"
        )
    if args.step12_dry_run:
        from src.train.losses import compute_loss
        from src.train.metrics import compute_all

        y_true = torch.tensor(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            dtype=torch.float32,
        )
        y_pred = torch.tensor(
            [[1.5, 1.0, 2.5], [4.5, 4.0, 5.5]],
            dtype=torch.float32,
        )
        var_weight = torch.tensor([[0.2, 0.4]], dtype=torch.float32)
        lag_prob = torch.tensor(
            [
                [
                    [0.7, 0.3],
                    [0.2, 0.8],
                ]
            ],
            dtype=torch.float32,
        )
        lambda_l1 = float(
            cfg.train.lambda_l1 if args.step12_lambda_l1 is None else args.step12_lambda_l1
        )
        lambda_entropy = float(
            cfg.train.lambda_entropy if args.step12_lambda_entropy is None else args.step12_lambda_entropy
        )
        use_pred = bool(getattr(cfg.train, "use_pred", True)) and not args.step12_disable_pred
        use_l1 = bool(getattr(cfg.train, "use_l1", True)) and not args.step12_disable_l1
        use_entropy = bool(getattr(cfg.train, "use_entropy", True)) and not args.step12_disable_entropy

        losses = compute_loss(
            y_pred=y_pred,
            y_true=y_true,
            var_weight=var_weight,
            lag_prob=lag_prob,
            lambda_l1=lambda_l1,
            lambda_entropy=lambda_entropy,
            enable_pred=use_pred,
            enable_l1=use_l1,
            enable_entropy=use_entropy,
        )
        metrics = compute_all(y_true=y_true, y_pred=y_pred)

        manual_pred = ((y_pred - y_true) ** 2).mean()
        manual_mae = (y_pred - y_true).abs().mean()
        manual_rmse = torch.sqrt(manual_pred)
        manual_mape = ((y_pred - y_true).abs() / y_true.abs().clamp(min=1e-8)).mean()
        manual_smape = (2.0 * (y_pred - y_true).abs() / (y_true.abs() + y_pred.abs()).clamp(min=1e-8)).mean()
        manual_l1 = var_weight.abs().mean()
        manual_entropy = -(lag_prob.clamp(min=1e-12) * (lag_prob.clamp(min=1e-12).log())).sum(dim=-1).mean()
        manual_pred_term = manual_pred if use_pred else torch.tensor(0.0)
        manual_l1_term = lambda_l1 * manual_l1 if use_l1 else torch.tensor(0.0)
        manual_entropy_term = lambda_entropy * manual_entropy if use_entropy else torch.tensor(0.0)
        manual_total = manual_pred_term + manual_l1_term + manual_entropy_term

        print(
            "step12_metrics="
            f"mse={metrics['mse'].item():.8f} mae={metrics['mae'].item():.8f} rmse={metrics['rmse'].item():.8f} "
            f"mape={metrics['mape'].item():.8f} smape={metrics['smape'].item():.8f}"
        )
        print(
            "step12_losses="
            f"pred={losses['pred'].item():.8f} l1={losses['l1'].item():.8f} "
            f"entropy={losses['entropy'].item():.8f} total={losses['total'].item():.8f}"
        )
        print(
            "step12_manual_check="
            f"pred_ok={torch.isclose(metrics['mse'], manual_pred, atol=1e-6, rtol=1e-6).item()} "
            f"mae_ok={torch.isclose(metrics['mae'], manual_mae, atol=1e-6, rtol=1e-6).item()} "
            f"rmse_ok={torch.isclose(metrics['rmse'], manual_rmse, atol=1e-6, rtol=1e-6).item()} "
            f"mape_ok={torch.isclose(metrics['mape'], manual_mape, atol=1e-6, rtol=1e-6).item()} "
            f"smape_ok={torch.isclose(metrics['smape'], manual_smape, atol=1e-6, rtol=1e-6).item()} "
            f"loss_ok={torch.isclose(losses['total'], manual_total, atol=1e-6, rtol=1e-6).item()} "
        )
        for name, value in {
            "mse": metrics["mse"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "mape": metrics["mape"],
            "smape": metrics["smape"],
            "loss_pred": losses["pred"],
            "loss_l1": losses["l1"],
            "loss_entropy": losses["entropy"],
            "loss_total": losses["total"],
            "manual_total": manual_total,
        }.items():
            if not torch.isfinite(value).all():
                raise RuntimeError(f"Step12 output contains non-finite value: {name}")

        if not (
            torch.isclose(metrics["mse"], manual_pred, atol=1e-6, rtol=1e-6)
            and torch.isclose(metrics["mae"], manual_mae, atol=1e-6, rtol=1e-6)
            and torch.isclose(metrics["rmse"], manual_rmse, atol=1e-6, rtol=1e-6)
            and torch.isclose(metrics["mape"], manual_mape, atol=1e-6, rtol=1e-6)
            and torch.isclose(metrics["smape"], manual_smape, atol=1e-6, rtol=1e-6)
            and torch.isclose(losses["total"], manual_total, atol=1e-6, rtol=1e-6)
        ):
            raise RuntimeError("Step12 manual check failed: metrics/loss mismatch with expected values.")
    if args.step13_train or args.step14_train:
        from src.train.trainer import ExoAgentTrainer, LossConfig, TrainerConfig
        from src.model.exoagent_model import ExoAgentModel
        step14_mode = bool(args.step14_train)
        requested_train_batch_size = (
            args.batch_size if args.batch_size is not None else int(cfg.train.batch_size)
        )
        if requested_train_batch_size is None or requested_train_batch_size <= 0:
            raise ValueError(f"Invalid train batch size: {requested_train_batch_size}")

        epochs = int(cfg.train.epochs) if args.step13_epochs is None else int(args.step13_epochs)
        if epochs <= 0:
            raise ValueError(f"Invalid epochs: {epochs}")

        step_name = "step14" if step14_mode else "step13"
        train_batch_size = requested_train_batch_size

        while train_batch_size >= 1:
            logger.info(
                "%s train attempt with batch_size=%d",
                step_name.upper(),
                train_batch_size,
            )
            train_loader, val_loader = _build_dataloaders(
                cfg=cfg,
                batch_size=train_batch_size,
                input_len=args.input_len,
                pred_len=args.pred_len,
            )
            if not train_loader:
                raise RuntimeError("No train batches available for Step13/Step14.")
            if not val_loader:
                raise RuntimeError("No val batches available for Step13/Step14.")

            model = ExoAgentModel(
                input_len=args.input_len,
                pred_len=args.pred_len,
                max_lag_k=int(cfg.model.max_lag_k),
                policy_type=resolved_policy_type,
                backbone=cfg.model.backbone,
                agent_hidden=int(cfg.model.agent_hidden),
                policy_temperature=resolved_policy_temperature,
                var_threshold=float(cfg.model.var_threshold),
                forecaster_hidden=args.forecaster_hidden,
                forecaster_dropout=args.forecaster_dropout,
            )
            model_cfg_meta = {
                "input_len": args.input_len,
                "pred_len": args.pred_len,
                "max_lag_k": int(cfg.model.max_lag_k),
                "policy_type": resolved_policy_type,
                "backbone": str(cfg.model.backbone),
                "agent_hidden": int(cfg.model.agent_hidden),
                "policy_temperature": resolved_policy_temperature,
                "var_threshold": float(cfg.model.var_threshold),
                "forecaster_hidden": args.forecaster_hidden,
                "forecaster_dropout": args.forecaster_dropout,
            }

            trainer = ExoAgentTrainer(
                model,
                device=device,
                cfg=TrainerConfig(
                    epochs=epochs,
                    lr=float(cfg.train.lr),
                    weight_decay=float(cfg.train.weight_decay),
                    grad_clip=float(cfg.train.grad_clip) if cfg.train.grad_clip is not None else None,
                    early_stop_patience=int(cfg.train.early_stop_patience),
                    use_amp=use_amp,
                ),
                loss_cfg=LossConfig(
                    use_pred=bool(getattr(cfg.train, "use_pred", True)),
                    use_l1=bool(getattr(cfg.train, "use_l1", True)),
                    use_entropy=bool(getattr(cfg.train, "use_entropy", True)),
                    lambda_l1=float(cfg.train.lambda_l1),
                    lambda_entropy=float(cfg.train.lambda_entropy),
                ),
                checkpoint_dir=args.step13_checkpoint_dir,
                logger=logger.info,
                use_amp=use_amp,
                model_config=model_cfg_meta,
            )
            try:
                summary = trainer.train(train_loader=train_loader, val_loader=val_loader)
            except Exception as error:  # noqa: BLE001
                if _is_oom_error(error) and train_batch_size > 1:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    next_bs = max(1, train_batch_size // 2)
                    if next_bs == train_batch_size:
                        raise
                    logger.info(
                        "step14_oom_retry previous_batch=%d next_batch=%d reason=%s",
                        train_batch_size,
                        next_bs,
                        str(error).strip().splitlines()[0],
                    )
                    train_batch_size = next_bs
                    continue
                raise

            print(
                f"{step_name}_train_done epochs_run={summary['epochs_run']} "
                f"best_epoch={summary['best_epoch']} "
                f"best_val_mae={summary['best_val_mae']:.6f} "
                f"early_stopped={summary['early_stopped']} "
                f"checkpoint={summary['checkpoint_path']} "
                f"batch_size={train_batch_size} "
                f"amp_enabled={use_amp}"
            )
            break


if __name__ == "__main__":
    main()
