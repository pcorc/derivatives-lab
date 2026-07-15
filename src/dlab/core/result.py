"""Result objects shared by every pricer.

Design contract (DESIGN.md, approved 2026-07-14):
- Greeks are RAW CALCULUS quantities (theta = dV/dt, vega = dV/dsigma, rho = dV/dr).
  Display scaling (per-day theta, per-vol-point vega, per-1% rho) happens at the
  presentation layer, never here.
- ``PricingResult.greeks`` is ``None`` unless the pricer was called with
  ``greeks=True`` (opt-in flag; sign-off decision 4).
- ``stderr`` is ``None`` for deterministic pricers, an array/float for Monte Carlo.
- ``diagnostics`` carries model-specific extras (convergence info, boundaries,
  parameter sensitivities, warnings) without polluting the core schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

ArrayLike = float | np.ndarray


@dataclass(slots=True)
class GreekVector:
    """Raw calculus Greeks. ``extras`` holds model-specific sensitivities,
    e.g. Heston's four vol-surface coordinates (dv0, dtheta, drho, dxi)."""

    delta: ArrayLike | None = None
    gamma: ArrayLike | None = None
    vega: ArrayLike | None = None
    theta: ArrayLike | None = None
    rho: ArrayLike | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PricingResult:
    price: ArrayLike
    greeks: GreekVector | None = None
    stderr: ArrayLike | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
