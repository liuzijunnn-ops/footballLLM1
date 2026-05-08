"""Metric sanity tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from footballllm.metrics.calibration import expected_calibration_error
from footballllm.metrics.fidelity import shap_rank_rho, sigma_frobenius_diff
from footballllm.metrics.joint import JointWeights, joint_score
from footballllm.metrics.utility import classification_metrics


def test_classification_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.1, 0.9, 1.0])
    m = classification_metrics(y, p)
    assert m["auc"] == 1.0
    assert 0.0 <= m["logloss"] < 0.2


def test_shap_rho_self():
    s = pd.Series([3.0, 1.0, 2.0], index=["a", "b", "c"])
    assert shap_rank_rho(s, s) == 1.0


def test_sigma_diff_self():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [4.0, 3.0, 2.0, 1.0]})
    diff, norm = sigma_frobenius_diff(df, df, ["x", "y"])
    assert diff == 0.0
    assert norm > 0


def test_ece_extreme():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    ece, table = expected_calibration_error(y, p, n_bins=2)
    assert 0.0 <= ece <= 1.0


def test_joint_score_in_range():
    out = joint_score(rho=0.5, auc=0.7, ece=0.1,
                      sigma_diff=0.2, sigma_norm=1.0,
                      weights=JointWeights())
    assert 0.0 <= out["J"] <= 1.0
