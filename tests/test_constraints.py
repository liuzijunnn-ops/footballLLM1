"""Constraints test: BMI re-derivation, range clipping, position fix."""
from __future__ import annotations

import numpy as np
import pandas as pd

from footballllm.postprocess.constraints import apply_constraints, violation_report


def test_bmi_recomputed(schema):
    df = pd.DataFrame({
        "Age": [22], "Height_cm": [180], "Weight_kg": [80],
        "Position": ["Forward"], "Training_Hours_Per_Week": [10.0],
        "Matches_Played_Past_Season": [20], "Previous_Injury_Count": [1],
        "Knee_Strength_Score": [70.0], "Hamstring_Flexibility": [70.0],
        "Reaction_Time_ms": [240.0], "Balance_Test_Score": [80.0],
        "Sprint_Speed_10m_s": [6.0], "Agility_Score": [80.0],
        "Sleep_Hours_Per_Night": [7.5], "Stress_Level_Score": [50.0],
        "Nutrition_Quality_Score": [80.0], "Warmup_Routine_Adherence": [1],
        "Injury_Next_Season": [0],
        "BMI": [99.9],                                    # nonsense
    })
    out = apply_constraints(df, schema)
    expected = 80 / (180 / 100) ** 2
    assert np.isclose(out["BMI"].iat[0], expected, atol=1e-6)


def test_position_fix(schema):
    df = pd.DataFrame({"Position": ["Centaur", "Forward"]})
    out = apply_constraints(df, schema)
    assert set(out["Position"]).issubset(set(schema.positions))


def test_range_clip(schema):
    df = pd.DataFrame({"Sleep_Hours_Per_Night": [-5.0, 99.0]})
    out = apply_constraints(df, schema)
    lo, hi = schema.ranges["Sleep_Hours_Per_Night"]
    assert out["Sleep_Hours_Per_Night"].between(lo, hi).all()


def test_violation_report_runs(schema):
    df = pd.DataFrame({
        "Position": ["Forward"] * 5, "Height_cm": [180] * 5,
        "Weight_kg": [80] * 5,
        "BMI": [80 / 1.8 ** 2] * 5,
        "Sleep_Hours_Per_Night": [7] * 5,
        "Warmup_Routine_Adherence": [0, 1, 0, 1, 1],
    })
    rep = violation_report(df, schema)
    # at minimum, dictionary contains the BMI key
    assert "bmi_violation_rate" in rep
