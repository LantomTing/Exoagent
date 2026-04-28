from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping


def ensure_dir(path: str | Path) -> Path:
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def dump_json(path: str | Path, payload: Mapping[str, Any] | Any) -> None:
    """
    Write pretty JSON.
    """
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as f:
        json_obj = payload
        if hasattr(payload, "__dict__"):
            json_obj = asdict(payload) if hasattr(payload, "__dataclass_fields__") else payload.__dict__
        json.dump(json_obj, f, ensure_ascii=False, indent=2)


def dump_metrics_csv(path: str | Path, metrics: Mapping[str, float]) -> None:
    """
    Write a simple metrics csv with columns: metric,value.
    """
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def dump_importance_csv(path: str | Path, variables: list[str], importances: list[float]) -> None:
    """
    Write variable importance CSV with columns: variable,importance.
    """
    if len(variables) != len(importances):
        raise ValueError(
            f"variables and importances length mismatch: {len(variables)} vs {len(importances)}"
        )

    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variable", "importance"])
        for variable, importance in zip(variables, importances):
            writer.writerow([variable, float(importance)])


def dump_lag_distribution_csv(
    path: str | Path,
    variables: list[str],
    lag_distribution: list[list[float]],
) -> None:
    """
    Write lag distributions to CSV.
    Columns: variable,lag_0,...,lag_K
    """
    if len(variables) != len(lag_distribution):
        raise ValueError(
            f"variables and lag_distribution row count mismatch: "
            f"{len(variables)} vs {len(lag_distribution)}"
        )
    if lag_distribution:
        expected_k = len(lag_distribution[0])
        for row in lag_distribution:
            if len(row) != expected_k:
                raise ValueError("lag_distribution rows must have the same length.")

    output_path = Path(path)
    ensure_dir(output_path.parent)
    lag_cols = [f"lag_{idx}" for idx in range(len(lag_distribution[0]) if lag_distribution else 0)]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variable", *lag_cols])
        for variable, row in zip(variables, lag_distribution):
            writer.writerow([variable, *[float(v) for v in row]])
