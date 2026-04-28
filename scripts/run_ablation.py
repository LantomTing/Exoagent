from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, config_to_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step18 ablation experiments.")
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
        help="Dotlist override, e.g. --set model.max_lag_k=24",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path. If missing, use default artifacts/checkpoints/step13/best.pt when exists.",
    )
    parser.add_argument(
        "--input-len",
        type=int,
        default=None,
        help="Override input_len for ablation inference.",
    )
    parser.add_argument(
        "--pred-len",
        type=int,
        default=None,
        help="Override pred_len for ablation inference.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for test windows.",
    )
    parser.add_argument(
        "--policy-type",
        choices=("differentiable", "llm"),
        default=None,
        help="Policy type for internal policy branch (ablation variants apply to policy outputs).",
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
        help="Agent policy hidden size.",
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
        "--ablation-seeds",
        type=str,
        default=None,
        help="Comma-separated seeds for ablation runs (default: cfg.exp.seed).",
    )
    parser.add_argument(
        "--ablation-output-prefix",
        type=str,
        default="",
        help="Prefix for ablation output files.",
    )
    parser.add_argument(
        "--ablation-output-dir",
        type=str,
        default=None,
        help="Output directory for ablation.json (defaults to config runtime.output_dir).",
    )
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Force CPU for ablation evaluation.",
    )
    parser.add_argument(
        "--include-full",
        action="store_true",
        help="Also evaluate full (non-ablation) baseline and report deltas vs full.",
    )
    parser.add_argument(
        "--no-checkpoint-model-config",
        action="store_true",
        help="Do not use model_config from checkpoint; use current config only.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print effective config only and skip experiment run.",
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

    from src.eval.ablation import (
        parse_seed_arg,
        run_ablation_experiment,
        save_ablation_reports,
    )

    output_dir = args.ablation_output_dir if args.ablation_output_dir is not None else cfg.runtime.output_dir
    input_len = int(args.input_len) if args.input_len is not None else int(cfg.model.input_len)
    pred_len = int(args.pred_len) if args.pred_len is not None else int(cfg.model.pred_len)
    batch_size = int(args.batch_size) if args.batch_size is not None else int(cfg.train.batch_size)

    default_ckpt = Path(cfg.runtime.output_dir) / "checkpoints" / "step13" / "best.pt"
    checkpoint = args.checkpoint
    if checkpoint is None and default_ckpt.exists():
        checkpoint = str(default_ckpt)

    scenarios = ["without_agent", "without_lag", "without_sparse"]
    if args.include_full:
        scenarios = scenarios + ["full"]

    seeds = parse_seed_arg(args.ablation_seeds, fallback=int(cfg.exp.seed))
    results, summary = run_ablation_experiment(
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
        scenarios=scenarios,
    )

    saved = save_ablation_reports(
        output_dir=output_dir,
        output_prefix=args.ablation_output_prefix,
        results=results,
        summary=summary,
    )

    print(
        "step18_ablation_done "
        f"seed_count={summary['seed_count']} json={saved['json_path']} "
        f"scenarios={list(summary['scenarios'].keys())}"
    )

    for key in ("without_agent", "without_lag", "without_sparse"):
        scenario_summary = summary["scenarios"].get(key, {})
        if not scenario_summary:
            continue
        mae = scenario_summary.get("mae", {})
        print(
            f"step18_summary scenario={key} "
            f"mae_mean={mae.get('mean', 0.0):.8f} "
            f"mae_std={mae.get('std', 0.0):.8f} "
            f"mae_min={mae.get('min', 0.0):.8f} "
            f"mae_max={mae.get('max', 0.0):.8f}"
        )

    for key in ("without_agent_vs_full", "without_lag_vs_full", "without_sparse_vs_full"):
        delta = summary["scenarios"].get(key, {})
        if not delta:
            continue
        mae = delta.get("mae", {})
        print(
            f"step18_delta scenario={key} "
            f"mae_mean_delta={mae.get('mean', 0.0):.8f} "
            f"mae_std_delta={mae.get('std', 0.0):.8f} "
            f"mae_min_delta={mae.get('min', 0.0):.8f} "
            f"mae_max_delta={mae.get('max', 0.0):.8f}"
        )


if __name__ == "__main__":
    main()
