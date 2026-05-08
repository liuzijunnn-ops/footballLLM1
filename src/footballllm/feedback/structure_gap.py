"""Knowledge channel · part 2: structural gap (correlation matrix + per-pair).

We report the Frobenius distance between Pearson correlation matrices,
plus the top-K feature pairs with the largest disagreement, so the LLM can
target inter-column structure (the thing TVAE wins on).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data.schema import Schema
from ..metrics.fidelity import sigma_frobenius_diff


@dataclass
class StructureGap:
    sigma_diff: float
    sigma_norm: float
    top_pair_deltas: pd.DataFrame      # cols: a, b, rho_real, rho_syn, delta


def _pair_table(corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = corr.columns
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            rows.append({"a": a, "b": b, "rho": float(corr.loc[a, b])})
    return pd.DataFrame(rows)


def compute_structure_gap(
    real: pd.DataFrame,
    syn: pd.DataFrame,
    schema: Schema,
    *,
    top_k: int = 5,
) -> StructureGap:
    cols = [c for c in schema.numeric_feature_cols() if c in real.columns and c in syn.columns]
    sigma_diff, sigma_norm = sigma_frobenius_diff(real, syn, cols)

    corr_r = real[cols].corr(method="pearson").fillna(0.0)
    corr_s = syn[cols].corr(method="pearson").fillna(0.0)
    pair_r = _pair_table(corr_r).rename(columns={"rho": "rho_real"})
    pair_s = _pair_table(corr_s).rename(columns={"rho": "rho_syn"})
    merged = pair_r.merge(pair_s, on=["a", "b"])
    merged["delta"] = merged["rho_syn"] - merged["rho_real"]
    top = (
        merged.assign(abs_delta=merged["delta"].abs())
              .sort_values("abs_delta", ascending=False)
              .drop(columns=["abs_delta"])
              .head(top_k)
              .reset_index(drop=True)
    )
    return StructureGap(sigma_diff=sigma_diff, sigma_norm=sigma_norm, top_pair_deltas=top)
