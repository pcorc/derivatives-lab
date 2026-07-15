"""Market state and scenario-grid helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Market:
    spot: float | np.ndarray
    rate: float
    div_yield: float = 0.0          # continuous carry q; b = rate - div_yield
    sigma: float | np.ndarray | None = None

    @property
    def carry(self) -> float:
        """Generalized cost of carry b = r - q. Set div_yield = rate for
        options on futures (Black-76, b = 0); div_yield = r - r_f for FX."""
        return self.rate - self.div_yield


def scenario_grid(
    spot: float,
    sigma: float,
    spot_shifts: np.ndarray | list[float] = (-0.10, -0.05, 0.0, 0.05, 0.10),
    vol_shifts: np.ndarray | list[float] = (-0.10, -0.05, 0.0, 0.05, 0.10),
) -> tuple[np.ndarray, np.ndarray]:
    """Spot x vol revaluation grid (relative spot shifts, absolute vol-point
    shifts in decimals). Returns broadcastable (S_grid, sigma_grid) meshes —
    the batch-pricing workload every pricer here is vectorized for."""
    s = spot * (1.0 + np.asarray(spot_shifts, dtype=float))
    v = np.maximum(sigma + np.asarray(vol_shifts, dtype=float), 1e-8)
    return np.meshgrid(s, v, indexing="ij")
