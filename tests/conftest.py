"""Shared pytest fixtures: load a real-data sample once for fast tests."""
from __future__ import annotations

import pandas as pd
import pytest

from footballllm.config import Config
from footballllm.data.schema import build_schema
from footballllm.data.splits import load_real_data, split_real_data


@pytest.fixture(scope="session")
def cfg():
    return Config.load()


@pytest.fixture(scope="session")
def schema(cfg):
    return build_schema(cfg)


@pytest.fixture(scope="session")
def real_df(cfg) -> pd.DataFrame:
    return load_real_data(cfg.resolve_path("paths.raw_csv"))


@pytest.fixture(scope="session")
def splits(real_df, cfg):
    return split_real_data(
        real_df,
        train_frac=float(cfg.get("data.split.train_frac")),
        holdout_frac=float(cfg.get("data.split.holdout_frac")),
        test_frac=float(cfg.get("data.split.test_frac")),
        seed=0,
    )
