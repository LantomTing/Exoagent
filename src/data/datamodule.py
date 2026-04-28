from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from numbers import Number
from typing import Any

import pandas as pd

from .transforms import AlignmentReport, run_step4_alignment


@dataclass
class DataModuleConfig:
    raw_path: str
    time_col: str
    target_col: str
    exog_cols: list[str]
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2
    add_missing_time: bool = True
    time_freq: str | None = None
    missing_strategy: str = "ffill_bfill"
    fallback_strategy: str = "mean"


@dataclass
class DataModule:
    config: DataModuleConfig
    aligned_df: pd.DataFrame | None = None
    last_report: AlignmentReport | None = None
    split_indices: dict[str, tuple[int, int]] | None = None
    window_specs: tuple[int, int] | None = None
    windows_cache: dict[str, tuple[list[list[float]], list[list[list[float]]], list[list[float]]]] | None = None

    @staticmethod
    def _to_plain_dict(cfg: dict | object) -> dict[str, Any]:
        if isinstance(cfg, dict):
            return cfg

        if hasattr(cfg, "to_container"):
            try:
                raw = cfg.to_container(resolve=True)  # type: ignore[union-attr]
                if isinstance(raw, dict):
                    return raw
                return dict(raw)
            except Exception:
                pass

        if hasattr(cfg, "__dict__"):
            return dict(vars(cfg))

        raise TypeError(f"Unsupported config type: {type(cfg)!r}")

    @staticmethod
    def _coerce_config_value(value: Any) -> Any:
        unwrap_depth = 0
        while True:
            if unwrap_depth > 8:
                break
            unwrap_depth += 1

            if hasattr(value, "to_container"):
                try:
                    return value.to_container(resolve=True)
                except Exception:
                    pass
            if hasattr(value, "_content"):
                try:
                    value = getattr(value, "_content")
                    continue
                except Exception:
                    pass
            if hasattr(value, "_value"):
                try:
                    v = getattr(value, "_value")
                    value = v() if callable(v) else v
                    continue
                except Exception:
                    pass
            if hasattr(value, "value"):
                try:
                    v = getattr(value, "value")
                    value = v() if callable(v) else v
                    continue
                except Exception:
                    pass
            if hasattr(value, "item"):
                try:
                    return value.item()  # type: ignore[misc]
                except Exception:
                    pass
            if callable(value):
                try:
                    value = value()
                    continue
                except Exception:
                    pass
            break

        if isinstance(value, (list, tuple)):
            return [DataModule._coerce_config_value(v) for v in value]
        if isinstance(value, dict):
            return {k: DataModule._coerce_config_value(v) for k, v in value.items()}
        return value

    @staticmethod
    def _coerce_ratio(value: Any, *, default: float) -> float:
        if value is None:
            return float(default)

        value = DataModule._coerce_config_value(value)
        if isinstance(value, bool):
            return float(int(value))
        if isinstance(value, Number):
            return float(value)

        try:
            return float(value)
        except Exception:
            text = str(value).strip()
            try:
                return float(text)
            except Exception as exc:
                raise TypeError(
                    f"Cannot coerce ratio-like config value to float: {value!r}"
                ) from exc

    @staticmethod
    def _unwrap_omegaconf_node(raw_cfg: dict[str, Any], max_depth: int = 3) -> dict[str, Any]:
        current = raw_cfg
        for _ in range(max_depth):
            if not isinstance(current, dict):
                break

            if "_content" in current and isinstance(current["_content"], dict):
                current = current["_content"]
                continue

            break
        return current

    @staticmethod
    def _unwrap_nested(raw_cfg: dict[str, Any]) -> dict[str, Any]:
        if "raw_path" in raw_cfg:
            return raw_cfg

        for key in ("data", "dataset", "module"):
            candidate = raw_cfg.get(key)
            if isinstance(candidate, dict) and "raw_path" in candidate:
                return candidate

        for _ in range(3):
            if isinstance(raw_cfg, dict) and "data" in raw_cfg and isinstance(raw_cfg["data"], dict):
                raw_cfg = raw_cfg["data"]  # type: ignore[assignment]
                if "raw_path" in raw_cfg:
                    return raw_cfg
            else:
                break

        return raw_cfg

    @classmethod
    def from_dict(cls, cfg: dict | object) -> "DataModule":
        raw_cfg = cls._to_plain_dict(cfg)
        raw_cfg = cls._unwrap_omegaconf_node(raw_cfg)
        raw_cfg = cls._unwrap_nested(raw_cfg)
        raw_cfg = {k: cls._coerce_config_value(v) for k, v in raw_cfg.items()}

        if "raw_path" not in raw_cfg:
            raise KeyError(
                "Data config missing 'raw_path'. "
                "Expected keys like {raw_path, time_col, target_col}, or nested under data.dataset. "
                f"Observed top-level keys: {list(raw_cfg.keys())}"
            )

        exog_cols: list[str] = []
        raw_exog = raw_cfg.get("exog_cols", [])
        if isinstance(raw_exog, str):
            exog_cols = [x for x in raw_exog.split(",") if x.strip()]
        else:
            exog_cols = [str(x) for x in (raw_exog or [])]

        align_cfg = raw_cfg.get("alignment", {})
        if not isinstance(align_cfg, dict):
            align_cfg = align_cfg.to_container(resolve=True) if hasattr(align_cfg, "to_container") else {}
        align_cfg = {k: cls._coerce_config_value(v) for k, v in align_cfg.items()}
        miss_cfg = raw_cfg.get("missing", {})
        if not isinstance(miss_cfg, dict):
            miss_cfg = miss_cfg.to_container(resolve=True) if hasattr(miss_cfg, "to_container") else {}
        miss_cfg = {k: cls._coerce_config_value(v) for k, v in miss_cfg.items()}

        return cls(
            config=DataModuleConfig(
                raw_path=str(raw_cfg["raw_path"]),
                time_col=str(raw_cfg["time_col"]),
                target_col=str(raw_cfg["target_col"]),
                exog_cols=exog_cols,
                train_ratio=cls._coerce_ratio(raw_cfg.get("train_ratio"), default=0.7),
                val_ratio=cls._coerce_ratio(raw_cfg.get("val_ratio"), default=0.1),
                test_ratio=cls._coerce_ratio(raw_cfg.get("test_ratio"), default=0.2),
                add_missing_time=bool(align_cfg.get("add_missing_time", True)),
                time_freq=str(align_cfg.get("time_freq")) if align_cfg.get("time_freq") is not None else None,
                missing_strategy=miss_cfg.get("strategy", "ffill_bfill"),
                fallback_strategy=miss_cfg.get("fallback", "mean"),
            )
        )

    def load(self) -> pd.DataFrame:
        raw_path = Path(self.config.raw_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw data file not found: {raw_path}")

        df = pd.read_csv(raw_path)
        aligned, report = run_step4_alignment(
            df=df,
            time_col=self.config.time_col,
            target_col=self.config.target_col,
            exog_cols=self.config.exog_cols,
            add_missing_time=self.config.add_missing_time,
            time_freq=self.config.time_freq,
            missing_strategy=self.config.missing_strategy,
            fallback_strategy=self.config.fallback_strategy,
        )
        self.aligned_df = aligned
        self.last_report = report
        return aligned

    def summary_text(self) -> str:
        if self.last_report is None:
            return "No data load yet. Call load() first."

        r = self.last_report
        lines = [
            "=== Data Alignment Summary (Step 4) ===",
            f"source_rows={r.source_rows}",
            f"invalid_time_rows={r.invalid_time_rows}",
            f"duplicate_time_rows={r.duplicate_time_rows}",
            f"rows_after_dedup={r.rows_deduped}",
            f"expected_full_rows={r.expected_full_rows}",
            f"added_rows_for_missing_time={r.added_rows_for_missing_time}",
            "missing_before=" + str(r.missing_before),
            "missing_after=" + str(r.missing_after),
            "filled_counts=" + str(r.filled_counts),
        ]
        return "\n".join(lines)

    def target_and_exog(self) -> tuple[pd.Series, pd.DataFrame]:
        if self.aligned_df is None:
            raise RuntimeError("Call load() before accessing target/exog data.")
        target = self.aligned_df[self.config.target_col]
        exog_cols = [c for c in self.aligned_df.columns if c != self.config.target_col]
        exog = self.aligned_df[exog_cols]
        return target, exog

    def as_arrays(self) -> tuple[list[str], list[float], pd.DataFrame]:
        if self.aligned_df is None:
            raise RuntimeError("Call load() before accessing arrays.")
        times = self.aligned_df.index.strftime("%Y-%m-%d %H:%M:%S").tolist()
        y = self.aligned_df[self.config.target_col]
        x = self.aligned_df.drop(columns=[self.config.target_col])
        return times, [float(v) for v in y.tolist()], x

    def setup(self, input_len: int, pred_len: int) -> "DataModule":
        if self.aligned_df is None:
            self.load()

        if self.aligned_df is None:
            raise RuntimeError("No aligned data available.")

        self.window_specs = (input_len, pred_len)
        return self

    def split_time_series(self, shuffle: bool = False) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        if self.aligned_df is None:
            raise RuntimeError("Call load() before split.")

        n = len(self.aligned_df)
        if n == 0:
            raise ValueError("Aligned data is empty.")

        if not 0 <= self.config.train_ratio <= 1:
            raise ValueError(f"Invalid train_ratio: {self.config.train_ratio}")
        if not 0 <= self.config.val_ratio <= 1:
            raise ValueError(f"Invalid val_ratio: {self.config.val_ratio}")
        if not 0 <= self.config.test_ratio <= 1:
            raise ValueError(f"Invalid test_ratio: {self.config.test_ratio}")
        if shuffle:
            raise ValueError("shuffle=True is not supported for time-series split.")

        total = self.config.train_ratio + self.config.val_ratio + self.config.test_ratio
        if total <= 0:
            raise ValueError("Split ratios must sum to a positive value.")
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio should equal 1.0, got {total}"
            )

        train_end = int(n * self.config.train_ratio)
        val_end = train_end + int(n * self.config.val_ratio)
        if val_end >= n:
            val_end = max(train_end, n - 1)
        test_end = n

        train_slice = (0, train_end)
        val_slice = (train_end, val_end)
        test_slice = (val_end, test_end)
        self.split_indices = {
            "train": train_slice,
            "val": val_slice,
            "test": test_slice,
        }
        return train_slice, val_slice, test_slice

    def _build_windows(
        self,
        data: pd.DataFrame,
        input_len: int,
        pred_len: int,
    ) -> tuple[list[list[float]], list[list[list[float]]], list[list[float]]]:
        if data.empty:
            return [], [], []

        target = data[self.config.target_col].to_numpy(dtype=float)
        exog = data.drop(columns=[self.config.target_col]).to_numpy(dtype=float)
        total = len(data)
        max_start = total - input_len - pred_len
        if max_start < 0:
            return [], [], []

        y_hist = []
        x_hist = []
        y_true = []

        for start in range(0, max_start + 1):
            end = start + input_len
            target_end = end + pred_len
            y_hist.append(target[start:end].tolist())
            x_hist.append(exog[start:end].tolist())
            y_true.append(target[end:target_end].tolist())

        return y_hist, x_hist, y_true

    def _slice_and_windows(
        self,
        split: tuple[int, int],
        input_len: int,
        pred_len: int,
    ) -> tuple[list[list[float]], list[list[list[float]]], list[list[float]]]:
        if self.aligned_df is None:
            raise RuntimeError("Call load() before building windows.")
        start, end = split
        return self._build_windows(self.aligned_df.iloc[start:end], input_len, pred_len)

    def build_split_windows(
        self,
        input_len: int,
        pred_len: int,
        *,
        ensure_non_empty: bool = False,
    ) -> dict[str, tuple[list[list[float]], list[list[list[float]]], list[list[float]]]]:
        if self.window_specs != (input_len, pred_len):
            self.setup(input_len=input_len, pred_len=pred_len)

        if self.split_indices is None:
            self.split_time_series()

        if self.split_indices is None:
            raise RuntimeError("Split not initialized.")

        windows = {}
        for name in ("train", "val", "test"):
            split = self.split_indices[name]
            windows[name] = self._slice_and_windows(split=split, input_len=input_len, pred_len=pred_len)

        if ensure_non_empty:
            for name, (y_hist, x_hist, y_true) in windows.items():
                if len(y_hist) == 0:
                    raise RuntimeError(f"{name} split has no windows with input_len={input_len}, pred_len={pred_len}.")
        self.windows_cache = windows
        return windows

    def train_dataloader(
        self,
        batch_size: int | None = None,
        input_len: int | None = None,
        pred_len: int | None = None,
    ) -> list[tuple[list[list[float]], list[list[list[float]]], list[list[float]]]]:
        if input_len is None or pred_len is None:
            if self.window_specs is None:
                raise RuntimeError("Call setup(input_len, pred_len) first.")
            input_len, pred_len = self.window_specs

        windows = self.build_split_windows(input_len=input_len, pred_len=pred_len)
        all_windows = windows["train"]
        if batch_size is None or batch_size <= 0:
            return list(zip(all_windows[0], all_windows[1], all_windows[2]))
        out: list[tuple[list[list[float]], list[list[list[float]]], list[list[float]]]] = []
        step = batch_size
        for i in range(0, len(all_windows[0]), step):
            y_b = all_windows[0][i : i + step]
            x_b = all_windows[1][i : i + step]
            t_b = all_windows[2][i : i + step]
            out.append((y_b, x_b, t_b))
        return out

    def val_dataloader(
        self,
        batch_size: int | None = None,
        input_len: int | None = None,
        pred_len: int | None = None,
    ) -> list[tuple[list[list[float]], list[list[list[float]]], list[list[float]]]]:
        if input_len is None or pred_len is None:
            if self.window_specs is None:
                raise RuntimeError("Call setup(input_len, pred_len) first.")
            input_len, pred_len = self.window_specs

        windows = self.build_split_windows(input_len=input_len, pred_len=pred_len)
        all_windows = windows["val"]
        if batch_size is None or batch_size <= 0:
            return list(zip(all_windows[0], all_windows[1], all_windows[2]))
        out: list[tuple[list[list[float]], list[list[list[float]]], list[list[float]]]] = []
        for i in range(0, len(all_windows[0]), batch_size):
            out.append((all_windows[0][i : i + batch_size], all_windows[1][i : i + batch_size], all_windows[2][i : i + batch_size]))
        return out

    def test_dataloader(
        self,
        batch_size: int | None = None,
        input_len: int | None = None,
        pred_len: int | None = None,
    ) -> list[tuple[list[list[float]], list[list[list[float]]], list[list[float]]]]:
        if input_len is None or pred_len is None:
            if self.window_specs is None:
                raise RuntimeError("Call setup(input_len, pred_len) first.")
            input_len, pred_len = self.window_specs

        windows = self.build_split_windows(input_len=input_len, pred_len=pred_len)
        all_windows = windows["test"]
        if batch_size is None or batch_size <= 0:
            return list(zip(all_windows[0], all_windows[1], all_windows[2]))
        out: list[tuple[list[list[float]], list[list[list[float]]], list[list[float]]]] = []
        for i in range(0, len(all_windows[0]), batch_size):
            out.append((all_windows[0][i : i + batch_size], all_windows[1][i : i + batch_size], all_windows[2][i : i + batch_size]))
        return out
