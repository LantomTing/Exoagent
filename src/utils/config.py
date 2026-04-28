from __future__ import annotations

from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf


GROUP_DIRS = {
    "model": "model",
    "data": "data",
    "train": "train",
    "exp": "exp",
}


def _load_group_config(configs_dir: Path, group: str, name: str) -> DictConfig:
    group_path = configs_dir / GROUP_DIRS[group] / f"{name}.yaml"
    if not group_path.exists():
        raise FileNotFoundError(f"Missing config file: {group_path}")
    return OmegaConf.load(group_path)


def load_config(
    config_path: str | Path = "configs/default.yaml",
    overrides: Iterable[str] | None = None,
) -> DictConfig:
    """
    Load and merge base config + grouped configs + CLI dotlist overrides.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Missing base config: {config_path}")

    configs_dir = config_path.parent
    base = OmegaConf.load(config_path)

    defaults = base.get("defaults")
    if defaults is None:
        raise ValueError("Base config must include a 'defaults' section.")

    merged = base
    for group in GROUP_DIRS:
        name = defaults.get(group)
        if name is None:
            raise ValueError(f"Missing defaults.{group} in {config_path}")
        merged = OmegaConf.merge(merged, _load_group_config(configs_dir, group, name))

    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))

    return merged


def config_to_yaml(cfg: DictConfig) -> str:
    return OmegaConf.to_yaml(cfg, resolve=True)
