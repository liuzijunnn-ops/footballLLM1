"""Joint scalar objective J that drives early stopping.

J = α·ρ + β·AUC + γ·(1 - ECE) + δ·(1 - ‖ΔΣ‖_F / ‖Σ_real‖_F)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JointWeights:
    alpha: float = 0.40
    beta:  float = 0.40
    gamma: float = 0.10
    delta: float = 0.10

    def normalised(self) -> "JointWeights":
        s = self.alpha + self.beta + self.gamma + self.delta
        if s <= 0:
            raise ValueError("joint weights must sum > 0")
        return JointWeights(self.alpha / s, self.beta / s, self.gamma / s, self.delta / s)


def joint_score(
    *,
    rho: float,
    auc: float,
    ece: float,
    sigma_diff: float,
    sigma_norm: float,
    weights: JointWeights,
) -> dict[str, float]:
    w = weights.normalised()
    sigma_term = max(0.0, 1.0 - sigma_diff / max(sigma_norm, 1e-9))
    cal_term = max(0.0, 1.0 - ece)
    j = (
        w.alpha * max(0.0, rho)
        + w.beta  * max(0.0, auc)
        + w.gamma * cal_term
        + w.delta * sigma_term
    )
    return {
        "J": float(j),
        "rho": float(rho),
        "auc": float(auc),
        "ece": float(ece),
        "sigma_diff": float(sigma_diff),
        "sigma_norm": float(sigma_norm),
        "sigma_term": float(sigma_term),
        "cal_term":   float(cal_term),
    }
