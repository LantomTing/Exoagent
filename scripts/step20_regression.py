from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Any, Callable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.datamodule import DataModule
from src.eval.ablation import (
    parse_seed_arg as parse_ablation_seed_arg,
    run_ablation_experiment,
    save_ablation_reports,
)
from src.eval.evaluate import (
    evaluate_test_set,
    save_evaluation_reports,
    save_interpretability_reports,
)
from src.eval.robustness import (
    parse_seed_arg as parse_robustness_seed_arg,
    run_robustness_experiment,
    save_robustness_reports,
)
from src.forecaster.registry import available_backbones
from src.model.exoagent_model import ExoAgentModel
from src.train.trainer import ExoAgentTrainer, LossConfig, TrainerConfig
from src.utils.config import config_to_yaml, load_config
from src.utils.io import dump_json
from src.utils.logger import setup_logger
from src.utils.seed import amp_enabled, pick_device, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 20 regression suite: train + eval + interpret + robustness + ablation."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Base config file.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Config override, e.g. --set train.epochs=3.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print effective config only and exit.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for all Step20 artifacts.",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default="step20_report.json",
        help="Regression checklist JSON filename.",
    )
    parser.add_argument("--input-len", type=int, default=None, help="Override model input length.")
    parser.add_argument("--pred-len", type=int, default=None, help="Override prediction horizon.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for all evaluation-like stages.")
    parser.add_argument(
        "--step20-train-epochs",
        type=int,
        default=None,
        help="Override training epochs.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="artifacts/checkpoints/step20",
        help="Checkpoint output directory.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path for eval/robustness/ablation. If omitted, use training output by default.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Global seed for initialization and training. Defaults to cfg.exp.seed.",
    )
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Force CPU for training and evaluation stages.",
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="Skip training and use provided/auto checkpoint path.",
    )
    parser.add_argument(
        "--skip-robustness",
        action="store_true",
        help="Skip robustness experiments.",
    )
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip ablation experiments.",
    )
    parser.add_argument(
        "--skip-interpretability",
        action="store_true",
        help="Skip interpretation export while still running test metrics.",
    )
    parser.add_argument(
        "--policy-type",
        choices=("differentiable", "llm"),
        default=None,
        help="Policy implementation for training and inference.",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=None,
        help="Temperature for mock LLM policy.",
    )
    parser.add_argument(
        "--agent-hidden",
        type=int,
        default=None,
        help="Policy hidden width.",
    )
    parser.add_argument(
        "--forecaster-hidden",
        type=int,
        default=128,
        help="Forecaster hidden width.",
    )
    parser.add_argument(
        "--forecaster-dropout",
        type=float,
        default=0.1,
        help="Forecaster dropout.",
    )
    parser.add_argument(
        "--robustness-seeds",
        type=str,
        default=None,
        help="Comma-separated seeds for robustness experiments (default: cfg.exp.seed).",
    )
    parser.add_argument(
        "--robustness-noise-ratio",
        type=float,
        default=0.2,
        help="Noise ratio for robustness noise scenario.",
    )
    parser.add_argument(
        "--robustness-noise-std",
        type=float,
        default=0.3,
        help="Noise std for robustness noise scenario.",
    )
    parser.add_argument(
        "--robustness-spurious-ratio",
        type=float,
        default=0.3,
        help="Spurious ratio for robustness spurious scenario.",
    )
    parser.add_argument(
        "--robustness-spurious-noise-std",
        type=float,
        default=0.3,
        help="Spurious noise std for robustness spurious scenario.",
    )
    parser.add_argument(
        "--robustness-output-prefix",
        type=str,
        default="",
        help="Prefix for robustness.json.",
    )
    parser.add_argument(
        "--robustness-output-dir",
        type=str,
        default=None,
        help="Output directory for robustness.json (defaults to output-dir).",
    )
    parser.add_argument(
        "--ablation-seeds",
        type=str,
        default=None,
        help="Comma-separated seeds for ablation experiments (default: cfg.exp.seed).",
    )
    parser.add_argument(
        "--ablation-output-prefix",
        type=str,
        default="",
        help="Prefix for ablation.json.",
    )
    parser.add_argument(
        "--ablation-output-dir",
        type=str,
        default=None,
        help="Output directory for ablation.json (defaults to output-dir).",
    )
    parser.add_argument(
        "--no-checkpoint-model-config",
        action="store_true",
        help="Do not reuse model_config stored in checkpoint for downstream stages.",
    )
    parser.add_argument(
        "--no-oom-fallback",
        action="store_true",
        help="Disable automatic batch-size fallback when OOM happens during training.",
    )
    return parser.parse_args()


def _resolve_policy_settings(
    cfg: object, cli_policy_type: str | None, cli_policy_temperature: float | None
) -> tuple[str, float]:
    model_cfg = getattr(cfg, "model", cfg)
    use_llm = bool(getattr(model_cfg, "use_llm_policy", False))
    default_policy_type = str(getattr(model_cfg, "policy_type", "differentiable")).lower().strip()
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


def _ensure_required_backbone(available: list[str], expected: str = "patchtst") -> None:
    if not available:
        raise RuntimeError("No forecaster backbones are registered.")
    if expected not in available:
        raise RuntimeError(f"Required default backbone '{expected}' is not registered.")


def _is_oom_error(error: BaseException) -> bool:
    message = str(error).lower()
    return (
        isinstance(error, torch.cuda.OutOfMemoryError)
        or "out of memory" in message
        or "cuda out of memory" in message
    )


def _build_dataloaders(
    cfg: object,
    batch_size: int,
    input_len: int,
    pred_len: int,
) -> tuple[list[tuple], list[tuple]]:
    data_cfg = DataModule.from_dict(cfg.data)
    data_cfg.setup(input_len=input_len, pred_len=pred_len)
    train_loader = data_cfg.train_dataloader(batch_size=batch_size, input_len=input_len, pred_len=pred_len)
    val_loader = data_cfg.val_dataloader(batch_size=batch_size, input_len=input_len, pred_len=pred_len)
    if not train_loader:
        raise RuntimeError("No train batches available for Step20 training.")
    if not val_loader:
        raise RuntimeError("No val batches available for Step20 training.")
    return train_loader, val_loader


def _run_training(
    cfg: object,
    *,
    input_len: int,
    pred_len: int,
    base_batch_size: int,
    epochs: int,
    policy_type: str,
    policy_temperature: float,
    agent_hidden: int | None,
    forecaster_hidden: int,
    forecaster_dropout: float,
    use_amp: bool,
    device: torch.device,
    checkpoint_dir: str,
    no_oom_fallback: bool,
    logger: Callable[[str], None] = print,
) -> tuple[dict[str, object], str]:
    train_batch_size = base_batch_size
    model_cfg = getattr(cfg, "model", cfg)
    train_cfg = getattr(cfg, "train", cfg)

    while train_batch_size >= 1:
        try:
            logger(f"step20_train_attempt batch_size={train_batch_size}")
            train_loader, val_loader = _build_dataloaders(
                cfg=cfg,
                batch_size=train_batch_size,
                input_len=input_len,
                pred_len=pred_len,
            )
            model = ExoAgentModel(
                input_len=input_len,
                pred_len=pred_len,
                max_lag_k=int(model_cfg.max_lag_k),
                policy_type=policy_type,
                backbone=str(model_cfg.backbone),
                agent_hidden=int(agent_hidden) if agent_hidden is not None else int(model_cfg.agent_hidden),
                policy_temperature=policy_temperature,
                var_threshold=float(model_cfg.var_threshold),
                forecaster_hidden=forecaster_hidden,
                forecaster_dropout=forecaster_dropout,
            )
            trainer = ExoAgentTrainer(
                model,
                device=device,
                cfg=TrainerConfig(
                    epochs=epochs,
                    lr=float(train_cfg.lr),
                    weight_decay=float(train_cfg.weight_decay),
                    grad_clip=float(train_cfg.grad_clip) if train_cfg.grad_clip is not None else None,
                    early_stop_patience=int(train_cfg.early_stop_patience),
                    use_amp=use_amp,
                ),
                loss_cfg=LossConfig(
                    use_pred=bool(getattr(train_cfg, "use_pred", True)),
                    use_l1=bool(getattr(train_cfg, "use_l1", True)),
                    use_entropy=bool(getattr(train_cfg, "use_entropy", True)),
                    lambda_l1=float(train_cfg.lambda_l1),
                    lambda_entropy=float(train_cfg.lambda_entropy),
                ),
                checkpoint_dir=Path(checkpoint_dir),
                logger=logger,
                use_amp=use_amp,
                model_config={
                    "input_len": input_len,
                    "pred_len": pred_len,
                    "max_lag_k": int(model_cfg.max_lag_k),
                    "policy_type": policy_type,
                    "backbone": str(model_cfg.backbone),
                    "agent_hidden": int(agent_hidden) if agent_hidden is not None else int(model_cfg.agent_hidden),
                    "policy_temperature": policy_temperature,
                    "var_threshold": float(model_cfg.var_threshold),
                    "forecaster_hidden": forecaster_hidden,
                    "forecaster_dropout": forecaster_dropout,
                },
            )
            summary = trainer.train(train_loader=train_loader, val_loader=val_loader)
            summary.setdefault("checkpoint_path", None)
            return summary, str(Path(checkpoint_dir) / "best.pt")
        except Exception as error:  # noqa: BLE001
            if no_oom_fallback or train_batch_size <= 1 or not _is_oom_error(error):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            next_batch = max(1, train_batch_size // 2)
            if next_batch == train_batch_size:
                raise
            logger(
                "step20_oom_retry "
                f"previous_batch={train_batch_size} next_batch={next_batch} reason={str(error).strip().splitlines()[0]}"
            )
            train_batch_size = next_batch


def _run_eval_and_interpretability(
    cfg: object,
    *,
    checkpoint: str | None,
    input_len: int,
    pred_len: int,
    batch_size: int,
    policy_type: str,
    policy_temperature: float,
    agent_hidden: int | None,
    forecaster_hidden: int,
    forecaster_dropout: float,
    output_dir: Path,
    force_cpu: bool,
    include_interpretability: bool,
    use_checkpoint_model_cfg: bool,
) -> tuple[dict[str, float], dict[str, str], dict[str, Any], dict[str, int]]:
    eval_result = evaluate_test_set(
        cfg=cfg,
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
        export_interpretability=include_interpretability,
        use_checkpoint_model_cfg=use_checkpoint_model_cfg,
    )

    eval_saved = save_evaluation_reports(output_dir=output_dir, output_prefix="", eval_result=eval_result)
    interp_saved = None
    if eval_result.interpretability is not None:
        interp_saved = save_interpretability_reports(
            output_dir=output_dir,
            output_prefix="",
            interpretability=eval_result.interpretability,
        )

    eval_meta = {
        "n_samples": eval_result.n_samples,
        "n_batches": eval_result.n_batches,
        "checkpoint": eval_result.checkpoint,
    }
    return eval_result.metrics, eval_saved, interp_saved or {}, eval_meta


def _run_robustness(
    cfg: object,
    *,
    seeds: list[int],
    checkpoint: str | None,
    input_len: int,
    pred_len: int,
    batch_size: int,
    policy_type: str,
    policy_temperature: float,
    agent_hidden: int | None,
    forecaster_hidden: int,
    forecaster_dropout: float,
    force_cpu: bool,
    use_checkpoint_model_cfg: bool,
    output_dir: Path,
    output_prefix: str,
    noise_ratio: float,
    noise_std: float,
    spurious_ratio: float,
    spurious_noise_std: float,
) -> tuple[dict[str, Any], dict[str, str]]:
    results, summary = run_robustness_experiment(
        cfg=cfg,
        seeds=seeds,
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
    saved = save_robustness_reports(
        output_dir=output_dir,
        output_prefix=output_prefix,
        results=results,
        summary=summary,
    )
    return summary, saved


def _run_ablation(
    cfg: object,
    *,
    seeds: list[int],
    checkpoint: str | None,
    input_len: int,
    pred_len: int,
    batch_size: int,
    policy_type: str,
    policy_temperature: float,
    agent_hidden: int | None,
    forecaster_hidden: int,
    forecaster_dropout: float,
    force_cpu: bool,
    use_checkpoint_model_cfg: bool,
    output_dir: Path,
    output_prefix: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    results, summary = run_ablation_experiment(
        cfg=cfg,
        seeds=seeds,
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
        scenarios=["without_agent", "without_lag", "without_sparse", "full"],
    )
    saved = save_ablation_reports(
        output_dir=output_dir,
        output_prefix=output_prefix,
        results=results,
        summary=summary,
    )
    return summary, saved


def _required_metric_fields() -> set[str]:
    return {"mse", "mae", "rmse", "mape", "smape"}


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.overrides)

    output_dir = Path(args.output_dir if args.output_dir is not None else cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir=str(output_dir), logger_name="exoagent-step20", level=logging.INFO)

    if args.summary_only:
        print("=== Effective Config ===")
        print(config_to_yaml(cfg))
        return

    input_len = int(args.input_len) if args.input_len is not None else int(cfg.model.input_len)
    pred_len = int(args.pred_len) if args.pred_len is not None else int(cfg.model.pred_len)
    batch_size = int(args.batch_size) if args.batch_size is not None else int(cfg.train.batch_size)
    train_epochs = int(args.step20_train_epochs) if args.step20_train_epochs is not None else int(cfg.train.epochs)
    policy_type, policy_temperature = _resolve_policy_settings(
        cfg=cfg,
        cli_policy_type=args.policy_type,
        cli_policy_temperature=args.policy_temperature,
    )
    device = torch.device("cpu") if args.force_cpu else pick_device(prefer_cuda=True)
    use_amp = amp_enabled(device=device, enabled_in_config=bool(cfg.train.amp))
    use_amp = bool(use_amp and device.type == "cuda")

    seed = int(args.seed) if args.seed is not None else int(cfg.exp.seed)
    set_global_seed(seed, deterministic=True)
    logger.info("Step20 seed set: %s", seed)
    print("Step20 seed initialized:", seed)

    run_report: dict[str, Any] = {
        "step": 20,
        "status": "running",
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "config_path": str(args.config),
        "runtime": {
            "device": str(device),
            "amp": use_amp,
            "seed": seed,
            "overrides": list(args.overrides),
        },
        "inputs": {
            "input_len": input_len,
            "pred_len": pred_len,
            "batch_size": batch_size,
            "train_epochs": train_epochs,
            "policy_type": policy_type,
            "policy_temperature": policy_temperature,
            "forecaster_hidden": args.forecaster_hidden,
            "forecaster_dropout": args.forecaster_dropout,
            "agent_hidden": args.agent_hidden,
        },
        "checks": {},
    }

    registered_backbones = available_backbones()
    _ensure_required_backbone(registered_backbones)
    run_report["backbones"] = registered_backbones
    run_report["checks"]["backbone_registry"] = {
        "passed": bool("patchtst" in registered_backbones),
        "registered_count": len(registered_backbones),
    }

    stage_results: dict[str, Any] = {}
    checkpoint_path = args.checkpoint

    try:
        if not args.no_train:
            print("=== Step20: Training ===")
            train_summary, ckpt = _run_training(
                cfg=cfg,
                input_len=input_len,
                pred_len=pred_len,
                base_batch_size=batch_size,
                epochs=train_epochs,
                policy_type=policy_type,
                policy_temperature=policy_temperature,
                agent_hidden=args.agent_hidden,
                forecaster_hidden=args.forecaster_hidden,
                forecaster_dropout=args.forecaster_dropout,
                use_amp=use_amp,
                device=device,
                checkpoint_dir=args.checkpoint_dir,
                no_oom_fallback=args.no_oom_fallback,
                logger=lambda message: logger.info("%s", message),
            )
            stage_results["train"] = {
                "status": "passed",
                "summary": train_summary,
                "checkpoint": ckpt,
            }
            checkpoint_path = ckpt
            print(
                "step20_train_done "
                f"epochs_run={train_summary['epochs_run']} "
                f"best_epoch={train_summary['best_epoch']} "
                f"best_val_mae={train_summary['best_val_mae']:.6f} "
                f"checkpoint={train_summary['checkpoint_path']}"
            )
        else:
            stage_results["train"] = {"status": "skipped", "checkpoint": checkpoint_path}
    except Exception as exc:  # noqa: BLE001
        stage_results["train"] = {"status": "failed", "error": str(exc)}
        run_report["checks"]["training"] = {"passed": False}
        run_report["status"] = "failed"
        dump_json(output_dir / args.report_name, run_report | {"stages": stage_results})
        raise

    if checkpoint_path is None:
        default_ckpt = Path(args.checkpoint_dir) / "best.pt"
        if default_ckpt.exists():
            checkpoint_path = str(default_ckpt)
        elif args.no_train:
            raise RuntimeError("No checkpoint available. Provide --checkpoint or run without --no-train.")

    try:
        print("=== Step20: Evaluation ===")
        metrics, eval_saved, interp_saved, eval_meta = _run_eval_and_interpretability(
            cfg=cfg,
            checkpoint=checkpoint_path,
            input_len=input_len,
            pred_len=pred_len,
            batch_size=batch_size,
            policy_type=policy_type,
            policy_temperature=policy_temperature,
            agent_hidden=args.agent_hidden,
            forecaster_hidden=args.forecaster_hidden,
            forecaster_dropout=args.forecaster_dropout,
            output_dir=output_dir,
            force_cpu=bool(args.force_cpu),
            include_interpretability=not args.skip_interpretability,
            use_checkpoint_model_cfg=not args.no_checkpoint_model_config,
        )
        stage_results["eval"] = {
            "status": "passed",
            "metrics": metrics,
            "metrics_artifacts": eval_saved,
            "meta": eval_meta,
        }
        if interp_saved:
            stage_results["interpretability"] = {
                "status": "passed",
                "artifacts": interp_saved,
            }
            print(
                "step20_interpretability_done "
                f"importance_csv={interp_saved['importance_csv']} "
                f"lag_distribution_csv={interp_saved['lag_distribution_csv']}"
            )
        else:
            stage_results["interpretability"] = {"status": "skipped"}
        print(
            "step20_eval_done "
            f"n_samples={eval_meta['n_samples']} "
            f"json={eval_saved['json_path']} csv={eval_saved['csv_path']} "
            f"mae={metrics.get('mae', 0.0):.6f} rmse={metrics.get('rmse', 0.0):.6f}"
        )
    except Exception as exc:  # noqa: BLE001
        stage_results["eval"] = {"status": "failed", "error": str(exc)}
        run_report["checks"]["evaluation"] = {"passed": False}
        run_report["status"] = "failed"
        dump_json(output_dir / args.report_name, run_report | {"stages": stage_results})
        raise

    if not args.skip_robustness:
        robustness_seeds = parse_robustness_seed_arg(args.robustness_seeds, fallback=int(cfg.exp.seed))
        try:
            print("=== Step20: Robustness ===")
            robustness_summary, robustness_saved = _run_robustness(
                cfg=cfg,
                seeds=robustness_seeds,
                checkpoint=checkpoint_path,
                input_len=input_len,
                pred_len=pred_len,
                batch_size=batch_size,
                policy_type=policy_type,
                policy_temperature=policy_temperature,
                agent_hidden=args.agent_hidden,
                forecaster_hidden=args.forecaster_hidden,
                forecaster_dropout=args.forecaster_dropout,
                force_cpu=bool(args.force_cpu),
                use_checkpoint_model_cfg=not args.no_checkpoint_model_config,
                output_dir=Path(args.robustness_output_dir) if args.robustness_output_dir else output_dir,
                output_prefix=args.robustness_output_prefix,
                noise_ratio=args.robustness_noise_ratio,
                noise_std=args.robustness_noise_std,
                spurious_ratio=args.robustness_spurious_ratio,
                spurious_noise_std=args.robustness_spurious_noise_std,
            )
            stage_results["robustness"] = {
                "status": "passed",
                "seed_count": robustness_summary.get("seed_count"),
                "scenarios": robustness_summary.get("scenarios"),
                "artifact": robustness_saved,
            }
            print(
                "step20_robustness_done "
                f"seed_count={robustness_summary.get('seed_count')} json={robustness_saved['json_path']}"
            )
        except Exception as exc:  # noqa: BLE001
            stage_results["robustness"] = {"status": "failed", "error": str(exc)}
            run_report["checks"]["robustness"] = {"passed": False}
            run_report["status"] = "failed"
            dump_json(output_dir / args.report_name, run_report | {"stages": stage_results})
            raise

    if not args.skip_ablation:
        ablation_seeds = parse_ablation_seed_arg(args.ablation_seeds, fallback=int(cfg.exp.seed))
        try:
            print("=== Step20: Ablation ===")
            ablation_summary, ablation_saved = _run_ablation(
                cfg=cfg,
                seeds=ablation_seeds,
                checkpoint=checkpoint_path,
                input_len=input_len,
                pred_len=pred_len,
                batch_size=batch_size,
                policy_type=policy_type,
                policy_temperature=policy_temperature,
                agent_hidden=args.agent_hidden,
                forecaster_hidden=args.forecaster_hidden,
                forecaster_dropout=args.forecaster_dropout,
                force_cpu=bool(args.force_cpu),
                use_checkpoint_model_cfg=not args.no_checkpoint_model_config,
                output_dir=Path(args.ablation_output_dir) if args.ablation_output_dir else output_dir,
                output_prefix=args.ablation_output_prefix,
            )
            stage_results["ablation"] = {
                "status": "passed",
                "seed_count": ablation_summary.get("seed_count"),
                "scenarios": ablation_summary.get("scenarios"),
                "artifact": ablation_saved,
            }
            print(
                "step20_ablation_done "
                f"seed_count={ablation_summary.get('seed_count')} json={ablation_saved['json_path']}"
            )
        except Exception as exc:  # noqa: BLE001
            stage_results["ablation"] = {"status": "failed", "error": str(exc)}
            run_report["checks"]["ablation"] = {"passed": False}
            run_report["status"] = "failed"
            dump_json(output_dir / args.report_name, run_report | {"stages": stage_results})
            raise

    stage_results.setdefault("eval", {"status": "failed"})
    stage_results.setdefault("train", {"status": "failed"})

    metrics = stage_results["eval"].get("metrics", {})
    interp = stage_results.get("interpretability", {})
    robustness = stage_results.get("robustness")
    ablation = stage_results.get("ablation")

    checks: dict[str, Any] = {}
    checks["training"] = {
        "passed": stage_results["train"]["status"] == "passed" or args.no_train,
        "checkpoint": stage_results["train"].get("checkpoint"),
        "best_val_mae": stage_results["train"].get("summary", {}).get("best_val_mae"),
    }
    checks["metrics_complete"] = {
        "passed": bool(metrics) and _required_metric_fields().issubset(set(metrics.keys())),
        "required_fields": sorted(_required_metric_fields()),
        "present_fields": sorted(metrics.keys()),
    }
    checks["interpretability"] = {
        "passed": args.skip_interpretability or interp.get("status") == "passed",
        "required_files": (
            ["importance_csv", "lag_distribution_csv"]
            if not args.skip_interpretability
            else []
        ),
        "artifacts": interp.get("artifacts"),
    }
    checks["robustness"] = {
        "passed": args.skip_robustness
        or (
            isinstance(robustness, dict)
            and robustness.get("status") == "passed"
            and bool(robustness.get("seed_count", 0) > 0)
        ),
        "seed_count": robustness.get("seed_count") if isinstance(robustness, dict) else None,
    }
    checks["ablation"] = {
        "passed": args.skip_ablation
        or (
            isinstance(ablation, dict)
            and ablation.get("status") == "passed"
            and bool(ablation.get("seed_count", 0) > 0)
        ),
        "seed_count": ablation.get("seed_count") if isinstance(ablation, dict) else None,
    }
    all_passed = all(
        item.get("passed") for item in checks.values()
    )
    checks["overall"] = {"passed": bool(all_passed)}

    run_report["stages"] = stage_results
    run_report["checks"] = {**run_report["checks"], **checks}
    run_report["status"] = "passed" if all_passed else "failed"

    report_path = output_dir / args.report_name
    dump_json(report_path, run_report)
    print(
        f"step20_regression_done status={run_report['status']} "
        f"report_path={report_path} "
        f"passed={run_report['status'] == 'passed'}"
    )
    print(json.dumps(run_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
