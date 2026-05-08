"""Static schema for the football injury dataset.

Centralising every assumption about column names, types and ranges in one
place keeps the rest of the codebase free of magic strings.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

COLUMNS: list[str] = [
    "Age", "Height_cm", "Weight_kg", "Position",
    "Training_Hours_Per_Week", "Matches_Played_Past_Season",
    "Previous_Injury_Count", "Knee_Strength_Score", "Hamstring_Flexibility",
    "Reaction_Time_ms", "Balance_Test_Score", "Sprint_Speed_10m_s",
    "Agility_Score", "Sleep_Hours_Per_Night", "Stress_Level_Score",
    "Nutrition_Quality_Score", "Warmup_Routine_Adherence",
    "Injury_Next_Season", "BMI",
]

POSITIONS: tuple[str, ...] = ("Goalkeeper", "Defender", "Midfielder", "Forward")
TARGET = "Injury_Next_Season"
CATEGORICAL = ("Position",)
BINARY_INT = ("Warmup_Routine_Adherence", "Injury_Next_Season")
INTEGER_COLS = (
    "Age", "Height_cm", "Weight_kg",
    "Matches_Played_Past_Season", "Previous_Injury_Count",
)


@dataclass(frozen=True)
class Schema:
    columns: list[str]
    target: str
    cat_cols: tuple[str, ...]
    integer_cols: tuple[str, ...]
    binary_int_cols: tuple[str, ...]
    positions: tuple[str, ...]
    ranges: dict[str, tuple[float, float]]
    derived: dict[str, str] = field(default_factory=dict)

    @property
    def numeric_cols(self) -> list[str]:
        return [c for c in self.columns if c not in self.cat_cols]

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in self.columns if c != self.target]

    def numeric_feature_cols(self) -> list[str]:
        return [c for c in self.feature_cols if c not in self.cat_cols]


def build_schema(cfg) -> Schema:
    raw_ranges = cfg.get("data.ranges", {}) or {}
    return Schema(
        columns=list(COLUMNS),
        target=TARGET,
        cat_cols=CATEGORICAL,
        integer_cols=INTEGER_COLS,
        binary_int_cols=BINARY_INT,
        positions=POSITIONS,
        ranges={k: (float(v[0]), float(v[1])) for k, v in raw_ranges.items()},
        derived=cfg.get("data.derived_cols", {}) or {},
    )


def coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in INTEGER_COLS:
        if col in out.columns:
            out[col] = out[col].round().astype("int64")
    for col in BINARY_INT:
        if col in out.columns:
            out[col] = out[col].clip(0, 1).round().astype("int64")
    return out
