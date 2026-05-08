"""Tiny YAML-backed config loader.

Layered loading:
    base.yaml  <- experiment.yaml  <- llm.yaml  <- CLI overrides

We deliberately keep this module dependency-light (PyYAML only). For richer
needs use OmegaConf, but for this project a flat dict + dotted access via
``Config.get("xgb.max_depth")`` is enough.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def _deep_merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


class Config:
    """Read-only dotted-key view over a nested dict."""

    def __init__(self, data: dict) -> None:
        self._data: dict = data

    @classmethod
    def load(
        cls,
        base: str = "base.yaml",
        experiment: str | None = "experiment.yaml",
        llm: str | None = "llm.yaml",
        overrides: Mapping | None = None,
    ) -> "Config":
        merged: dict = load_yaml(CONFIG_DIR / base)
        if experiment is not None:
            merged = _deep_merge(merged, load_yaml(CONFIG_DIR / experiment))
        if llm is not None:
            merged = _deep_merge(merged, {"llm": load_yaml(CONFIG_DIR / llm)})
        if overrides:
            merged = _deep_merge(merged, dict(overrides))

        # env-var promotion: LLM_PROVIDER overrides llm.provider
        if (env_prov := os.environ.get("LLM_PROVIDER")):
            merged.setdefault("llm", {})["provider"] = env_prov
        return cls(merged)

    # --- access -----------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self._data
        for k in dotted.split("."):
            if not isinstance(cur, Mapping) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def as_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def repo_root(self) -> Path:
        return REPO_ROOT

    def resolve_path(self, dotted: str) -> Path:
        rel = self.get(dotted)
        if rel is None:
            raise KeyError(dotted)
        p = Path(rel)
        return p if p.is_absolute() else REPO_ROOT / p
