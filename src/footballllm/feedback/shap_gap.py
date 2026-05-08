"""Knowledge channel · part 1: SHAP rank gap between real- and synth-trained
XGBoost models.

We train *two* XGBoost models — one on the real train split and one on the
synthetic batch — then compare their TreeSHAP-derived feature importance
(mean |SHAP| over the real holdout split). The comparison gives:
    - per-feature delta rank
    - Spearman ρ on the importance vectors
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from ..data.schema import Schema
from ..metrics.fidelity import shap_rank_rho
from ..models.xgb import XGBModel, train_xgb


@dataclass
class ShapGap:
    rho: float
    importance_real: pd.Series        # indexed by feature
    importance_syn: pd.Series
    rank_delta: pd.DataFrame          # cols: feature, rank_real, rank_syn, delta


def _mean_abs_shap(model: XGBModel, df: pd.DataFrame) -> pd.Series:
    x = model.encode(df)
    explainer = shap.TreeExplainer(model.booster)
    sv = explainer.shap_values(x.values)
    if isinstance(sv, list):                      # legacy multiclass output
        sv = sv[1]
    sv = np.asarray(sv)
    return pd.Series(np.abs(sv).mean(axis=0), index=x.columns).sort_values(ascending=False)


def compute_shap_gap(
    *,
    schema: Schema,
    real_train: pd.DataFrame,
    syn_train: pd.DataFrame,
    real_holdout: pd.DataFrame,
    xgb_params: dict,
) -> ShapGap:
    real_model = train_xgb(real_train, schema, xgb_params)
    syn_model  = train_xgb(syn_train,  schema, xgb_params)

    imp_r = _mean_abs_shap(real_model, real_holdout)
    imp_s = _mean_abs_shap(syn_model,  real_holdout)

    rho = shap_rank_rho(imp_r, imp_s)

    feats = imp_r.index.union(imp_s.index)
    rk_r = imp_r.reindex(feats).rank(ascending=False, method="min")
    rk_s = imp_s.reindex(feats).rank(ascending=False, method="min")
    rank_delta = pd.DataFrame({
        "feature":   feats,
        "rank_real": rk_r.values,
        "rank_syn":  rk_s.values,
        "delta":     (rk_s - rk_r).values,
    }).sort_values("delta", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    return ShapGap(
        rho=float(rho),
        importance_real=imp_r,
        importance_syn=imp_s,
        rank_delta=rank_delta,
    )
