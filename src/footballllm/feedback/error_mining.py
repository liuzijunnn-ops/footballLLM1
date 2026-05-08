"""Utility channel · error mining (the EDDE part of LoopTool).

For every misclassified holdout sample we compute its local SHAP vector,
cluster them with KMeans, then summarise each cluster as a Profile dict the
prompt template can render in plain language.

We also extract a "boundary" subset (|p − 0.5| < window).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans

from ..data.schema import Schema
from ..models.xgb import XGBModel


@dataclass
class ErrorCluster:
    cluster_id: int
    n: int
    profile: dict[str, dict[str, float]]   # {feature: {"mean":..., "std":...}}
    typical_position: str
    typical_label: int
    typical_pred: int


@dataclass
class ErrorClusterReport:
    clusters: list[ErrorCluster] = field(default_factory=list)
    boundary_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    n_errors: int = 0
    n_boundary: int = 0


def _profile_for(
    df: pd.DataFrame, schema: Schema
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for col in schema.numeric_feature_cols():
        if col in df.columns:
            summary[col] = {
                "mean": float(df[col].mean()),
                "std":  float(df[col].std(ddof=0)),
            }
    return summary


def mine_error_clusters(
    *,
    model: XGBModel,
    holdout: pd.DataFrame,
    schema: Schema,
    n_clusters: int = 6,
    boundary_window: float = 0.10,
    seed: int = 0,
) -> ErrorClusterReport:
    target = schema.target
    y = holdout[target].astype(int).values
    proba = model.predict_proba(holdout)
    pred = (proba >= 0.5).astype(int)
    err_mask = pred != y

    n_errors = int(err_mask.sum())
    boundary_mask = np.abs(proba - 0.5) < boundary_window
    n_boundary = int(boundary_mask.sum())

    report = ErrorClusterReport(n_errors=n_errors, n_boundary=n_boundary)

    if n_boundary > 0:
        report.boundary_summary = _profile_for(holdout.loc[boundary_mask], schema)

    if n_errors == 0:
        return report

    err_df = holdout.loc[err_mask].reset_index(drop=True)
    encoded = model.encode(err_df)
    explainer = shap.TreeExplainer(model.booster)
    shap_local = explainer.shap_values(encoded.values)
    if isinstance(shap_local, list):
        shap_local = shap_local[1]

    k = max(1, min(n_clusters, n_errors))
    if k == 1 or n_errors < k:
        labels = np.zeros(n_errors, dtype=int)
    else:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(np.asarray(shap_local))

    for cid in range(int(labels.max()) + 1):
        idx = labels == cid
        if not idx.any():
            continue
        sub = err_df.loc[idx]
        pos_mode = (
            sub["Position"].mode().iat[0] if "Position" in sub.columns else "Mixed"
        )
        report.clusters.append(
            ErrorCluster(
                cluster_id=int(cid),
                n=int(idx.sum()),
                profile=_profile_for(sub, schema),
                typical_position=str(pos_mode),
                typical_label=int(sub[target].mode().iat[0]),
                typical_pred=int(pred[err_mask][idx].mean().round()),
            )
        )
    return report
