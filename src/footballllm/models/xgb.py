"""Thin XGBoost wrapper.

Encodes Position via one-hot inside the wrapper so callers can pass a
DataFrame with a categorical Position column directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from ..data.schema import Schema


@dataclass
class XGBModel:
    booster: xgb.XGBClassifier
    feature_cols: list[str]              # final ordered feature column names
    schema: Schema

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        x = pd.get_dummies(df.drop(columns=[self.schema.target], errors="ignore"),
                           columns=list(self.schema.cat_cols),
                           dtype=float)
        # Make sure column order matches training time
        for c in self.feature_cols:
            if c not in x.columns:
                x[c] = 0.0
        return x[self.feature_cols]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = self._encode(df)
        return self.booster.predict_proba(x.values)[:, 1]

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(df) >= threshold).astype(int)

    def encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Public access to the engineered feature matrix (for SHAP)."""
        return self._encode(df)


def train_xgb(
    df: pd.DataFrame,
    schema: Schema,
    params: dict[str, Any],
) -> XGBModel:
    if schema.target not in df.columns:
        raise KeyError(f"target {schema.target} missing")
    y = df[schema.target].astype(int).values

    x = pd.get_dummies(df.drop(columns=[schema.target]),
                       columns=list(schema.cat_cols),
                       dtype=float)
    feature_cols = list(x.columns)

    booster = xgb.XGBClassifier(**params)
    booster.fit(x.values, y)
    return XGBModel(booster=booster, feature_cols=feature_cols, schema=schema)
