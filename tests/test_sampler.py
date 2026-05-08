"""Sampler tests — empirical_spec_from_real + sample_from_spec round-trip."""
from __future__ import annotations

import numpy as np

from footballllm.generators.sampler import empirical_spec_from_real, sample_from_spec


def test_sampler_roundtrip(real_df, schema):
    spec = empirical_spec_from_real(real_df, schema, n_per_cell_default=20)
    df = sample_from_spec(schema, spec, seed=0, target_n=160)
    assert len(df) >= 150 and len(df) <= 180
    assert set(df["Position"]).issubset(set(schema.positions))
    assert set(df[schema.target]).issubset({0, 1})
    # Means should be within a few std of empirical
    real_mean = real_df["Stress_Level_Score"].mean()
    assert abs(df["Stress_Level_Score"].mean() - real_mean) < 8.0


def test_sampler_handles_empty_spec(schema):
    from footballllm.generators.base import GenerationSpec
    df = sample_from_spec(schema, GenerationSpec(), seed=0, target_n=80)
    assert len(df) > 0
    assert not df.isna().all().any()
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
