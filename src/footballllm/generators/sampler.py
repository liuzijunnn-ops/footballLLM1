"""Per-cell Gaussian-copula sampler driven by a GenerationSpec.

Given:
    - per (Position, Injury) cell:
        - target row count
        - per-feature mean/std
        - optional list of pairwise correlations
we sample multivariate normal in a transformed space, map back through the
target marginals, and concatenate. This is the "local sampler" called by
both LLMGenerator (when the LLM emits a spec) and MockLLMClient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.schema import Schema
from .base import GenerationSpec


def _sample_cell(
    schema: Schema,
    n: int,
    stats: dict[str, dict[str, float]],
    corr_pairs: list[dict],
    rng: np.random.Generator,
) -> pd.DataFrame:
    feats = [c for c in schema.numeric_feature_cols() if c in stats]
    if not feats:
        feats = schema.numeric_feature_cols()
    d = len(feats)
    cov = np.eye(d)
    fmap = {f: i for i, f in enumerate(feats)}
    for pair in corr_pairs:
        a, b, rho = pair.get("a"), pair.get("b"), float(pair.get("rho", 0.0))
        if a in fmap and b in fmap:
            cov[fmap[a], fmap[b]] = rho
            cov[fmap[b], fmap[a]] = rho
    cov = _nearest_psd(cov)
    z = rng.multivariate_normal(mean=np.zeros(d), cov=cov, size=n)
    out = {}
    for i, f in enumerate(feats):
        s = stats.get(f, {})
        mean = np.clip(float(s.get("mean", 0.0)), -1e6, 1e6)
        std  = np.clip(max(float(s.get("std", 1.0)), 1e-6), 0, 1e6)
        out[f] = mean + std * z[:, i]
    df = pd.DataFrame(out)
    # Safety: replace any NaN/inf that slipped through.
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df


def _nearest_psd(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Project to nearest PSD by clipping eigenvalues and re-symmetrising."""
    sym = (mat + mat.T) / 2
    w, v = np.linalg.eigh(sym)
    w = np.clip(w, eps, None)
    return (v * w) @ v.T


def sample_from_spec(
    schema: Schema,
    spec: GenerationSpec,
    *,
    seed: int,
    target_n: int | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    if not spec.n_per_cell:
        # No spec -> uniform over the 8 cells
        for pos in schema.positions:
            for lab in (0, 1):
                spec.n_per_cell[(pos, lab)] = 100

    # Optionally rescale to target_n
    total = sum(spec.n_per_cell.values())
    scale = (target_n / total) if target_n and total > 0 else 1.0

    for (pos, lab), n in spec.n_per_cell.items():
        n_eff = max(1, int(round(n * scale)))
        stats = spec.cell_stats.get((pos, lab), {})
        corr  = spec.cell_corr.get((pos, lab), [])
        df = _sample_cell(schema, n_eff, stats, corr, rng)
        df["Position"] = pos
        df[schema.target] = int(lab)
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    # Add columns that are not in feats but expected (BMI is recomputed
    # downstream by constraints; Warmup_Routine_Adherence is binary).
    if "Warmup_Routine_Adherence" not in out.columns:
        out["Warmup_Routine_Adherence"] = rng.integers(0, 2, size=len(out))
    if "BMI" not in out.columns:
        out["BMI"] = 0.0
    # Reorder
    cols = [c for c in schema.columns if c in out.columns]
    return out[cols].sample(frac=1.0, random_state=seed).reset_index(drop=True)


def empirical_spec_from_real(
    real_train: pd.DataFrame,
    schema: Schema,
    *,
    n_per_cell_default: int = 100,
) -> GenerationSpec:
    """Extracts cell stats from real data — used as Round-0 zero-shot spec
    and as a starting point for the mock LLM client.
    """
    spec = GenerationSpec()
    for pos in schema.positions:
        for lab in (0, 1):
            sub = real_train[
                (real_train["Position"] == pos) & (real_train[schema.target] == lab)
            ]
            spec.n_per_cell[(pos, lab)] = n_per_cell_default
            cell_stats: dict[str, dict[str, float]] = {}
            for col in schema.numeric_feature_cols():
                if col in sub.columns and len(sub) > 1:
                    cell_stats[col] = {
                        "mean": float(sub[col].mean()),
                        "std":  float(max(sub[col].std(ddof=0), 1e-3)),
                    }
            spec.cell_stats[(pos, lab)] = cell_stats
            # top-5 absolute correlations
            corr = sub[schema.numeric_feature_cols()].corr().fillna(0.0)
            pairs: list[dict] = []
            cols = corr.columns
            for i, a in enumerate(cols):
                for b in cols[i + 1:]:
                    pairs.append({"a": a, "b": b, "rho": float(corr.loc[a, b])})
            pairs.sort(key=lambda d: abs(d["rho"]), reverse=True)
            spec.cell_corr[(pos, lab)] = pairs[:8]
    return spec
