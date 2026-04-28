from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, config_to_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 15 evaluation and export metrics reports.")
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
        "--checkpoint",
        type=str,
        default=None,
        help="Optional model checkpoint path for test-time evaluation. If missing, use best.ckpt from default run dir when exists.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=None,
        help="Override model input length for evaluation.",
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=None,
        help="Override prediction horizon for evaluation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for test dataloader. Default from config train.batch_size.",
    )
    parser.add_argument(
        "--policy-type",
        choices=("differentiable", "llm"),
        default=None,
        help="Policy type for model forward. If omitted, use model config.",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=None,
        help="Temperature for mock LLM policy. If omitted, use model config.",
    )
    parser.add_argument(
        "--agent-hidden",
        type=int,
        default=None,
        help="Agent policy hidden size. By default uses config value unless checkpoint model config is used.",
    )
    parser.add_argument(
        "--forecaster-hidden",
        type=int,
        default=128,
        help="Forecaster hidden size.",
    )
    parser.add_argument(
        "--forecaster-dropout",
        type=float,
        default=0.1,
        help="Forecaster dropout.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for metrics.json and metrics.csv. Defaults to config runtime.output_dir.",
    )
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Force CPU for evaluation.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print effective config only and skip metric export.",
    )
    parser.add_argument(
        "--step16-interpretability",
        action="store_true",
        help="Also export interpretation artifacts (importance.csv and lag_distribution.csv) from test split.",
    )
    parser.add_argument(
        "--step17-robustness",
        action="store_true",
        help="Run Step17 robustness experiments.",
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
        help="Noise injection ratio in scenario 1.",
    )
    parser.add_argument(
        "--robustness-noise-std",
        type=float,
        default=0.3,
        help="Noise std in scenario 1.",
    )
    parser.add_argument(
        "--robustness-spurious-ratio",
        type=float,
        default=0.3,
        help="Spurious variable ratio in scenario 2.",
    )
    parser.add_argument(
        "--robustness-spurious-noise-std",
        type=float,
        default=0.3,
        help="Noise std used to build spurious variables.",
    )
    parser.add_argument(
        "--robustness-output-prefix",
        type=str,
        default="",
        help="Prefix for robustness output filenames.",
    )
    parser.add_argument(
        "--robustness-output-dir",
        type=str,
        default=None,
        help="Output directory for robustness.json (defaults to output-dir).",
    )
    parser.add_argument(
        "--interpretability-output-prefix",
        type=str,
        default="",
        help="Optional prefix for interpretation file names (default: '').",
    )
    parser.add_argument(
        "--no-checkpoint-model-config",
        action="store_true",
        help="Do not use model config saved in checkpoint when loading. Use current config only.",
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


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.overrides)

    if args.summary_only:
        print("=== Effective Config ===")
        print(config_to_yaml(cfg))
        return

    policy_type, policy_temperature = _resolve_policy_settings(
        cfg=cfg,
        cli_policy_type=args.policy_type,
        cli_policy_temperature=args.policy_temperature,
    )

    from src.eval.evaluate import (
        evaluate_test_set,
        save_evaluation_reports,
        save_interpretability_reports,
    )
    from src.eval.robustness import (
        parse_seed_arg,
        run_robustness_experiment,
        save_robustness_reports,
    )

    output_dir = args.output_dir if args.output_dir is not None else cfg.runtime.output_dir
    input_len = int(args.input_len) if args.input_len is not None else int(cfg.model.input_len)
    pred_len = int(args.pred_len) if args.pred_len is not None else int(cfg.model.pred_len)
    batch_size = int(args.batch_size) if args.batch_size is not None else int(cfg.train.batch_size)

    default_ckpt = Path(cfg.runtime.output_dir) / "checkpoints" / "step13" / "best.pt"
    checkpoint = args.checkpoint
    if checkpoint is None and default_ckpt.exists():
        checkpoint = str(default_ckpt)

    if args.step17_robustness:
        robustness_output_dir = (
            args.robustness_output_dir if args.robustness_output_dir is not None else output_dir
        )
        seeds = parse_seed_arg(args.robustness_seeds, fallback=int(cfg.exp.seed))
        results, summary = run_robustness_experiment(
            cfg=cfg,
            seeds=seeds,
            input_len=input_len,
            pred_len=pred_len,
            batch_size=batch_size,
            checkpoint=checkpoint,
            policy_type=policy_type,
            policy_temperature=policy_temperature,
            agent_hidden=args.agent_hidden,
            forecaster_hidden=args.forecaster_hidden,
            forecaster_dropout=args.forecaster_dropout,
            force_cpu=args.force_cpu,
            use_checkpoint_model_cfg=not args.no_checkpoint_model_config,
            noise_ratio=args.robustness_noise_ratio,
            noise_std=args.robustness_noise_std,
            spurious_ratio=args.robustness_spurious_ratio,
            spurious_noise_std=args.robustness_spurious_noise_std,
        )
        saved = save_robustness_reports(
            output_dir=robustness_output_dir,
            output_prefix=args.robustness_output_prefix,
            results=results,
            summary=summary,
        )
        print(
            "step17_robustness_done "
            f"seed_count={summary['seed_count']} json={saved['json_path']} "
            f"scenarios={list(summary['scenarios'].keys())}"
        )
        for scenario in ("clean", "noise", "spurious"):
            scenario_summary = summary["scenarios"].get(scenario, {})
            if not scenario_summary:
                continue
            mae = scenario_summary.get("mae", {})
            print(
                f"step17_summary scenario={scenario} "
                f"mae_mean={mae.get('mean', 0.0):.8f} "
                f"mae_std={mae.get('std', 0.0):.8f} "
                f"mae_min={mae.get('min', 0.0):.8f} "
                f"mae_max={mae.get('max', 0.0):.8f}"
            )

        for scenario in ("noise", "spurious"):
            delta = summary["scenarios"].get(f"{scenario}_vs_clean", {})
            if not delta:
                continue
            mae = delta.get("mae", {})
            print(
                f"step17_delta scenario={scenario} "
                f"mae_mean_delta={mae.get('mean', 0.0):.8f} "
                f"mae_std_delta={mae.get('std', 0.0):.8f} "
                f"mae_min_delta={mae.get('min', 0.0):.8f} "
                f"mae_max_delta={mae.get('max', 0.0):.8f}"
            )
        return

    result = evaluate_test_set(
        cfg=cfg,
        input_len=input_len,
        pred_len=pred_len,
        batch_size=batch_size,
        checkpoint=checkpoint,
        policy_type=policy_type,
        policy_temperature=policy_temperature,
        agent_hidden=args.agent_hidden,
        forecaster_hidden=args.forecaster_hidden,
        forecaster_dropout=args.forecaster_dropout,
        force_cpu=args.force_cpu,
        export_interpretability=args.step16_interpretability,
        use_checkpoint_model_cfg=not args.no_checkpoint_model_config,
    )

    saved = save_evaluation_reports(output_dir=output_dir, output_prefix="", eval_result=result)
    interp_saved: dict[str, str] | None = None
    if result.interpretability is not None:
        interp_saved = save_interpretability_reports(
            output_dir=output_dir,
            output_prefix=args.interpretability_output_prefix,
            interpretability=result.interpretability,
        )

    print(
        "step15_eval_done "
        f"n_samples={result.n_samples} n_batches={result.n_batches} "
        f"json={saved['json_path']} csv={saved['csv_path']} "
        + " ".join([f"{k}={v:.8f}" for k, v in sorted(result.metrics.items())])
    )
    if interp_saved is not None and result.interpretability is not None:
        print(
            "step16_interpretability_done "
            f"variables={result.interpretability.n_variables} "
            f"n_lags={result.interpretability.n_lags} "
            f"sample_count={result.interpretability.n_samples} "
            f"importance_csv={interp_saved['importance_csv']} "
            f"lag_distribution_csv={interp_saved['lag_distribution_csv']}"
        )


if __name__ == "__main__":
    main()
