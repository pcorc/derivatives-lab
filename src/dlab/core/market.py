"""Market state and scenario-grid helpers.

Purpose
    ``Market`` is the immutable market snapshot that ``dlab.price(option, market, model=...)``
    prices against: spot S, continuously compounded rate r, continuous carry / dividend yield q
    (cost of carry b = r - q) and an optional Black-Scholes volatility sigma.

Equations
    carry b = r - q;  forward F(T) = S e^{(r - q) T}  (``Market.forward``).

Units
    spot in currency units; rate, div_yield, sigma annualized decimals (ACT/365F); T in years.
    Black-76: div_yield = rate (b = 0, F = S); FX / Garman-Kohlhagen: div_yield = r_foreign.

Validation (plan Phase 1, docs/conventions.md §5), in ``__post_init__``
    * spot is required: None (or a None element in a list) raises ValueError, because
      ``np.asarray(None, dtype=float)`` would silently turn it into NaN;
    * spot >= 0 elementwise (S = 0 is valid: pricers return their limits);
    * sigma is None (no Black-Scholes volatility given) or >= 0 elementwise (sigma = 0 is valid:
      forward-moneyness limits);
    * rate and div_yield must be finite, as scalars AND elementwise as arrays (one rule; arrays
      broadcast for scenarios); a non-numeric rate / div_yield (string, None, object) raises the
      same named ValueError (Phase 2; before: numpy's raw 'could not convert' ValueError or a
      TypeError);
    * D-inf (Phase 2): +/-inf spot or sigma raises ValueError naming the field ("invalid Market:
      spot S must be finite or NaN ..."), via ``check_lognormal_inputs``; so does an infinite or
      non-numeric T in ``forward``;
    * NaN spot / sigma are accepted and propagate to NaN prices (missing data stays visibly
      missing); negative rates and yields are valid.

Sources: IMPLEMENTATION_PLAN §1.2 (rows ``api.py, market.py`` and "Option/Market validation"),
    §2.2 (``market.py``: validation, forward); docs/conventions.md §5 input policy; Phase 2
    interface contract §1 (D-inf), §9.

Limitations
    * ``sigma`` is a single flat volatility (scalar or array), not a surface; models that do not use
      it (Heston) ignore it.
    * ``forward`` assumes continuous carry (no discrete dividends).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._util.arrays import as_float_array
from .._util.validate import check_lognormal_inputs


def _has_none(x) -> bool:
    """True if ``x`` is None or a list / tuple / object array holding a None element."""
    if x is None:
        return True
    if isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.dtype == object):
        flat = np.asarray(x, dtype=object).ravel()
        return any(e is None for e in flat)
    return False


def _check_not_none(prefix: str = "", **fields) -> None:
    """Raise ValueError for a required numeric input given as None.

    ``np.asarray(None, dtype=float)`` is NaN, so without this check a None would silently become
    'missing data' and price to NaN. NaN itself stays a valid (propagating) input.
    Shared by Market, Option and black_scholes (candidate for dlab._util.validate)."""
    for name, x in fields.items():
        if _has_none(x):
            raise ValueError(f"{prefix}{name} must not be None (pass NaN to mark a missing value)")


def _check_finite(name: str, x) -> None:
    """rate / div_yield: real-numeric and finite (scalar or every entry; NaN and +/-inf raise).
    Non-numeric input (a string, None, an object) raises the same named ValueError instead of
    numpy's raw conversion error."""
    msg = f"Market.{name} must be finite (scalar or every array entry), got {x!r}"
    try:
        a = as_float_array(x, f"Market.{name}")
    except ValueError:
        raise ValueError(msg) from None
    if not np.all(np.isfinite(a)):
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Market:
    spot: float | np.ndarray
    rate: float
    div_yield: float = 0.0          # continuous carry q; b = rate - div_yield
    sigma: float | np.ndarray | None = None

    def __post_init__(self) -> None:
        _check_not_none("invalid Market: ", spot=self.spot)
        try:
            check_lognormal_inputs(S=self.spot, sigma=self.sigma)
        except ValueError as exc:
            raise ValueError(f"invalid Market: {exc}") from None
        _check_finite("rate", self.rate)
        _check_finite("div_yield", self.div_yield)

    @property
    def carry(self) -> float:
        """Generalized cost of carry b = r - q. Set div_yield = rate for
        options on futures (Black-76, b = 0); div_yield = r - r_f for FX."""
        return self.rate - self.div_yield

    def forward(self, T):
        """Forward price F(T) = spot * exp((rate - div_yield) * T) for T in years (T >= 0).

        Broadcasts over array T and array Market fields; F(0) = spot; NaN spot gives NaN.
        Raises ValueError for T None, non-numeric, +/-inf or T < 0 (elementwise)."""
        _check_not_none("Market.forward: ", T=T)
        check_lognormal_inputs(T=T)   # named errors for non-numeric / inf / negative T
        T = np.asarray(T, dtype=float)
        return np.asarray(self.spot, dtype=float) * np.exp(
            (np.asarray(self.rate, dtype=float) - np.asarray(self.div_yield, dtype=float)) * T
        )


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
