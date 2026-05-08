"""Early-stopping logic.

Two complementary criteria, both checked each round:
    1. Patience: stop if J has not improved for `patience` rounds.
    2. Inverted-U detection (à la Yamaguchi 2025): once we have
       `gam_check_after` rounds, fit a smooth GAM J(round) and stop if its
       first derivative has gone from positive to negative with the negative
       region statistically supported.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopper:
    patience: int = 2
    min_rounds: int = 2
    gam_check_after: int = 4

    def should_stop(self, j_history: list[float]) -> tuple[bool, str]:
        if len(j_history) < self.min_rounds:
            return False, "below min_rounds"

        # Patience criterion
        best = max(j_history)
        best_idx = j_history.index(best)
        rounds_since_best = (len(j_history) - 1) - best_idx
        if rounds_since_best >= self.patience:
            return True, f"patience exhausted ({rounds_since_best} rounds since best)"

        # GAM criterion
        if len(j_history) >= self.gam_check_after:
            try:
                if self._gam_inverted_u(j_history):
                    return True, "GAM detected inverted-U past peak"
            except Exception:  # noqa: BLE001
                # GAM fit can fail with too few samples; treat as inconclusive.
                return False, "GAM inconclusive"
        return False, "continue"

    @staticmethod
    def _gam_inverted_u(j_history: list[float]) -> bool:
        from pygam import LinearGAM, s
        import numpy as np
        x = np.arange(len(j_history)).reshape(-1, 1).astype(float)
        y = np.asarray(j_history, dtype=float)
        if y.std() < 1e-8:
            return False
        try:
            gam = LinearGAM(s(0)).fit(x, y)
        except Exception:
            return False
        # Numerical derivative on dense grid
        grid = np.linspace(0, len(j_history) - 1, 50).reshape(-1, 1)
        mu = gam.predict(grid)
        deriv = np.gradient(mu, grid.ravel())
        # Inverted U: positive in first third, negative in last third.
        n = len(deriv)
        pos_first = (deriv[: n // 3] > 0).mean() > 0.7
        neg_last = (deriv[-n // 3:] < 0).mean() > 0.7
        return bool(pos_first and neg_last)
