"""Expected Calibration Error (equal-frequency binning) + per-bin table."""
from __future__ import annotations

import numpy as np
import pandas as pd


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    if len(y_true) == 0:
        return float("nan"), pd.DataFrame()
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    if len(edges) < 2:                                  # degenerate case
        edges = np.array([0.0, 1.0])
    bins = np.digitize(y_prob, edges[1:-1], right=True)
    rows: list[dict] = []
    ece = 0.0
    for b in range(int(bins.max()) + 1):
        mask = bins == b
        if not mask.any():
            continue
        prob_mean = float(y_prob[mask].mean())
        acc_mean = float(y_true[mask].mean())
        weight = float(mask.mean())
        ece += weight * abs(prob_mean - acc_mean)
        rows.append({
            "bin": b,
            "lo":  float(edges[b]),
            "hi":  float(edges[b + 1]),
            "n":   int(mask.sum()),
            "prob_mean": prob_mean,
            "acc_mean":  acc_mean,
            "gap": prob_mean - acc_mean,
        })
    return float(ece), pd.DataFrame(rows)
