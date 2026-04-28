from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass
class AlignmentReport:
    source_rows: int
    invalid_time_rows: int
    duplicate_time_rows: int
    rows_deduped: int
    expected_full_rows: int
    added_rows_for_missing_time: int
    missing_before: dict[str, int]
    missing_after: dict[str, int]
    filled_counts: dict[str, int]


def _ensure_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    cols = list(columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    return df[cols]


def _infer_time_freq(index: pd.Index) -> pd.Timedelta | None:
    if len(index) < 3:
        return None

    deltas = pd.Series(index.to_numpy().astype("int64")).diff().dropna()
    if len(deltas) == 0:
        return None

    deltas = pd.to_timedelta(deltas, unit="ns")
    deltas = deltas[deltas > pd.Timedelta(0)]
    if len(deltas) == 0:
        return None

    if len(deltas) <= 1:
        return deltas.mode().iloc[0]

    most_common_delta, freq_count = Counter(deltas.astype("int64")).most_common(1)[0]
    most_common_delta = pd.to_timedelta(most_common_delta, unit="ns")
    support_ratio = freq_count / len(deltas)
    if support_ratio < 0.5:
        return None

    # Guardrail to avoid implausible dominant frequencies (e.g. mis-detect 1s for 1h data).
    median_delta = deltas.median()
    if most_common_delta <= pd.Timedelta(0):
        return None
    if most_common_delta < median_delta / 10:
        return None
    if most_common_delta > median_delta * 10:
        return None

    return most_common_delta


def coerce_numeric_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    non_numeric_counts: dict[str, int] = {}
    out = df.copy()
    for col in columns:
        before = out[col].isna().sum()
        out[col] = pd.to_numeric(out[col], errors="coerce")
        after = out[col].isna().sum()
        non_numeric_counts[col] = int(after - before)
    return out, non_numeric_counts


def align_and_fill_time(
    df: pd.DataFrame,
    time_col: str,
    add_missing_time: bool = True,
    time_freq: str | pd.Timedelta | None = None,
) -> tuple[pd.DataFrame, AlignmentReport]:
    source_rows = len(df)

    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    invalid_time_rows = int(out[time_col].isna().sum())
    out = out.dropna(subset=[time_col])

    out = out.sort_values(time_col)
    duplicate_time_rows = int(out[time_col].duplicated().sum())
    out = out.drop_duplicates(subset=[time_col], keep="last")
    rows_deduped = len(out)

    out = out.set_index(time_col).sort_index()
    expected_full_rows = len(out)
    rows_before_fill = expected_full_rows
    added_rows = 0

    if add_missing_time and len(out) > 1:
        freq = pd.to_timedelta(time_freq) if time_freq else None
        if freq is None:
            freq = _infer_time_freq(out.index)

        if freq is not None:
            full_index = pd.date_range(start=out.index.min(), end=out.index.max(), freq=freq)
            expected_full_rows = len(full_index)
            max_expand_ratio = 20

            if expected_full_rows <= rows_before_fill * max_expand_ratio:
                out = out.reindex(full_index)
                added_rows = expected_full_rows - rows_before_fill
                expected_full_rows = len(out)
            else:
                # Guardrail triggered: keep original index when expansion is suspicious.
                added_rows = 0
                expected_full_rows = rows_before_fill

            out.index.name = time_col

    return out, AlignmentReport(
        source_rows=source_rows,
        invalid_time_rows=invalid_time_rows,
        duplicate_time_rows=duplicate_time_rows,
        rows_deduped=rows_deduped,
        expected_full_rows=expected_full_rows,
        added_rows_for_missing_time=max(added_rows, 0),
        missing_before={},
        missing_after={},
        filled_counts={},
    )


def fill_missing_values(
    df: pd.DataFrame,
    strategy: str = "ffill_bfill",
    fallback_strategy: str = "mean",
    columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    out = df.copy()
    fill_counts: dict[str, int] = {}

    if columns is None:
        columns = list(out.columns)

    for col in columns:
        if col not in out.columns:
            continue

        before = int(out[col].isna().sum())
        if before == 0:
            fill_counts[col] = 0
            continue

        if strategy == "ffill":
            out[col] = out[col].ffill()
        elif strategy == "bfill":
            out[col] = out[col].bfill()
        elif strategy == "ffill_bfill":
            out[col] = out[col].ffill().bfill()
        elif strategy == "interpolate":
            out[col] = out[col].interpolate(limit_direction="both")
        elif strategy == "none":
            pass
        else:
            raise ValueError(f"Unsupported missing strategy: {strategy}")

        if out[col].isna().any():
            if fallback_strategy == "mean":
                fill_value = out[col].mean()
            elif fallback_strategy == "median":
                fill_value = out[col].median()
            elif fallback_strategy == "zero":
                fill_value = 0.0
            elif fallback_strategy == "none":
                fill_value = pd.NA
            else:
                raise ValueError(f"Unsupported fallback strategy: {fallback_strategy}")

            if pd.isna(fill_value):
                pass
            else:
                out[col] = out[col].fillna(fill_value)

        after = int(out[col].isna().sum())
        fill_counts[col] = before - after

    return out, fill_counts


def run_step4_alignment(
    df: pd.DataFrame,
    time_col: str,
    target_col: str,
    exog_cols: list[str] | None,
    add_missing_time: bool = True,
    time_freq: str | pd.Timedelta | None = None,
    missing_strategy: str = "ffill_bfill",
    fallback_strategy: str = "mean",
) -> tuple[pd.DataFrame, AlignmentReport]:
    exog_cols = list(exog_cols or [])

    if len(exog_cols) == 0:
        exog_cols = [c for c in df.columns if c not in {time_col, target_col}]

    out = _ensure_columns(df, [time_col, target_col, *exog_cols])

    out, report = align_and_fill_time(
        out[[time_col, target_col, *exog_cols]],
        time_col=time_col,
        add_missing_time=add_missing_time,
        time_freq=time_freq,
    )

    all_numeric_cols = [target_col, *exog_cols]
    out, _ = coerce_numeric_columns(out, all_numeric_cols)
    report.missing_before = {c: int(out[c].isna().sum()) for c in all_numeric_cols}

    out, missing_fills = fill_missing_values(
        out,
        strategy=missing_strategy,
        fallback_strategy=fallback_strategy,
        columns=all_numeric_cols,
    )
    report.filled_counts = missing_fills
    report.missing_after = {c: int(out[c].isna().sum()) for c in all_numeric_cols}
    return out, report
