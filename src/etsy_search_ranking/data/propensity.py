"""Inverse Propensity Scoring (IPW) for position-bias correction (Section 2.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class PropensityModel:
    """Power-law examination propensity estimator calibrated on counterfactual random slices."""

    eta: float = 1.0
    max_weight: float = 10.0
    position_propensities: Dict[int, float] | None = None

    def fit(
        self,
        logged_positions: np.ndarray,
        clicks: np.ndarray,
        is_random_slice: np.ndarray,
    ) -> "PropensityModel":
        """Estimate P(examine | pos) = pos^(-eta) from the counterfactual random slice."""
        rand_mask = is_random_slice.astype(bool)
        if np.sum(rand_mask) < 20:
            # Fallback to all positions if random slice is too small
            rand_mask = np.ones_like(logged_positions, dtype=bool)

        pos = logged_positions[rand_mask]
        clk = clicks[rand_mask]

        unique_pos = np.sort(np.unique(pos))
        ctrs = np.array([clk[pos == p].mean() for p in unique_pos], dtype=np.float64)
        p1 = max(ctrs[0], 1e-4)
        rel_ctr = np.clip(ctrs / p1, 1e-3, 1.5)

        try:
            popt, _ = curve_fit(
                lambda k, eta: np.power(k, -eta),
                unique_pos.astype(np.float64),
                rel_ctr,
                p0=[1.0],
                bounds=(0.1, 3.0),
            )
            self.eta = float(popt[0])
        except Exception:
            self.eta = 1.0

        self.position_propensities = {
            int(p): float(np.power(float(p), -self.eta)) for p in unique_pos
        }
        return self

    def predict_propensity(self, positions: np.ndarray) -> np.ndarray:
        """Predict examination probability at each logged position."""
        return np.power(np.maximum(positions.astype(np.float64), 1.0), -self.eta)

    def ipw_weights(self, positions: np.ndarray) -> np.ndarray:
        """Compute clipped Inverse Propensity Weights: 1 / P(examine | pos)."""
        prop = self.predict_propensity(positions)
        return np.clip(1.0 / np.maximum(prop, 1e-4), 1.0, self.max_weight)


def compute_ipw_weights(
    logged_positions: np.ndarray,
    clicks: np.ndarray,
    is_random_slice: np.ndarray,
    max_weight: float = 10.0,
) -> tuple[np.ndarray, PropensityModel]:
    """Convenience helper to fit a PropensityModel and return IPW weights."""
    model = PropensityModel(max_weight=max_weight).fit(
        logged_positions=logged_positions,
        clicks=clicks,
        is_random_slice=is_random_slice,
    )
    return model.ipw_weights(logged_positions), model
