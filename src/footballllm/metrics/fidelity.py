"""Fidelity metrics: SHAP rank ρ and correlation-matrix Frobenius distance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def shap_rank_rho(
    importance_real: pd.Series,
    importance_syn: pd.Series,
) -> float:
    """Spearman rho on (mean |SHAP|) feature importances.

    Both inputs are pd.Series indexed by feature name. Missing features are
    treated as 0.
    """
    idx = importance_real.index.union(importance_syn.index)
    r = importance_real.reindex(idx).fillna(0.0).values
    s = importance_syn.reindex(idx).fillna(0.0).values
    if r.std() == 0 or s.std() == 0:
        return 0.0
    rho, _ = spearmanr(r, s)
    return float(rho) if not np.isnan(rho) else 0.0


def sigma_frobenius_diff(
    real: pd.DataFrame,
    syn: pd.DataFrame,
    cols: list[str],
) -> tuple[float, float]:
    """Returns (||Σ_real - Σ_syn||_F, ||Σ_real||_F).

    Both matrices are computed via Pearson correlation on `cols`.
    """
    sigma_r = real[cols].corr(method="pearson").fillna(0.0).values
    sigma_s = syn[cols].corr(method="pearson").fillna(0.0).values
    diff = float(np.linalg.norm(sigma_r - sigma_s, ord="fro"))
    norm_r = float(np.linalg.norm(sigma_r, ord="fro"))
    return diff, norm_r
