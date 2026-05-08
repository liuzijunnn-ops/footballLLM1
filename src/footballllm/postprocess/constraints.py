"""Hard constraints applied to every synthetic batch.

These are the *non-statistical* invariants:
    - column ranges  (e.g. Sleep ∈ [3, 11])
    - integer-typed columns
    - binary [0,1] columns
    - BMI = Weight / (Height/100) ** 2  (recomputed, not generated)
    - Position ∈ {Goalkeeper, Defender, Midfielder, Forward}

We expose two functions:
    apply_constraints(df)     → enforces them, returning a new DataFrame
    violation_report(df)      → counts violations *before* fixing, used as
                                  feedback signal in the knowledge channel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.schema import POSITIONS, Schema


def violation_report(df: pd.DataFrame, schema: Schema) -> dict[str, float]:
    n = len(df)
    if n == 0:
        return {}
    rep: dict[str, float] = {}

    # Range violations
    range_viol = 0
    for col, (lo, hi) in schema.ranges.items():
        if col in df.columns:
            range_viol += int(((df[col] < lo) | (df[col] > hi)).sum())
    rep["range_violation_rate"] = range_viol / max(n * len(schema.ranges), 1)

    # BMI mismatch (>5 % off the formula)
    if {"BMI", "Height_cm", "Weight_kg"}.issubset(df.columns):
        expected = df["Weight_kg"] / (df["Height_cm"] / 100.0) ** 2
        rep["bmi_violation_rate"] = float(
            (np.abs(df["BMI"] - expected) / expected.replace(0, np.nan) > 0.05).mean()
        )
    # Position violations
    if "Position" in df.columns:
        rep["position_violation_rate"] = float((~df["Position"].isin(POSITIONS)).mean())
    # Binary cols
    for col in schema.binary_int_cols:
        if col in df.columns:
            rep[f"{col}_violation_rate"] = float(
                (~df[col].isin([0, 1])).mean()
            )
    return rep


def apply_constraints(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    out = df.copy()

    # Position fix: anything off-vocab → most-common in this batch
    if "Position" in out.columns:
        bad = ~out["Position"].isin(POSITIONS)
        if bad.any():
            fallback = (
                out.loc[~bad, "Position"].mode().iat[0]
                if (~bad).any()
                else POSITIONS[0]
            )
            out.loc[bad, "Position"] = fallback

    # Clip ranges
    for col, (lo, hi) in schema.ranges.items():
        if col in out.columns:
            out[col] = out[col].clip(lower=lo, upper=hi)

    # Integer + binary coercion — must guard against NaN/inf first.
    for col in schema.integer_cols:
        if col in out.columns:
            out[col] = out[col].fillna(0).replace([np.inf, -np.inf], 0).round().astype("int64")
    for col in schema.binary_int_cols:
        if col in out.columns:
            out[col] = out[col].fillna(0).replace([np.inf, -np.inf], 0).clip(0, 1).round().astype("int64")

    # Recompute BMI from W/H — single source of truth
    if {"Height_cm", "Weight_kg"}.issubset(out.columns):
        out["BMI"] = out["Weight_kg"] / (out["Height_cm"] / 100.0) ** 2

    return out
