"""Variance-swap notional conversion, exact payoff, vega-notional tangent and convexity gap [M].

Purpose
    Pure, vectorized kernels for the variance-swap payoff in contract units (decision V8): realized
    vol and strike in vol pts, notionals in currency per vol pt / per var pt. Used by
    ``VarSwapTerms`` (conventions), ``mark_variance_swap`` (expiry limit) and the VS Figure 1 plot
    data (``dlab.viz``).

Equations (K = strike_vol_pts, s = realized_vol_pts, all in vol pts; N_var currency per var pt)
    N_var = N_vega / (2 K),  N_vega = 2 K N_var          (spec §3.2; verified claim VS1)
    payoff            V_T = N_var (min(s^2, cap) - K^2)   (cap None -> uncapped; cap in var pts,
                      (2.5 K)^2 by default in ``VarSwapTerms``, verified claim VS14)
    tangent_payoff    N_vega (s - K) = 2 K N_var (s - K)  (first-order Taylor of s^2 at K)
    linearization_gap N_var (s - K)^2                     (= payoff - tangent, uncapped; verified
                      claim VS2): >= 0 for a long (N_var > 0), so the exact payoff dominates its
                      tangent everywhere except at s = K; the sign follows the side

Units
    payoff, tangent and gap in currency (the notional's); see ``varswaps.conventions.UNITS``.

Shapes and input policy (R1)
    All-scalar input gives a Python float; any input with ndim >= 1 gives a float64 array of the
    broadcast shape ((1,) stays (1,)). Every numeric input broadcasts (vectorized over sigma_R,
    the strike and the notional). ValueError naming the argument for: a strike <= 0, non-finite,
    or below 1 vol pt without ``allow_small_strike=True`` (transposed-units guard, V8);
    realized vol < 0 or non-finite (realized inputs refuse NaN: no silent drop); a non-finite
    notional (zero and negative notionals are allowed: the sign is the side); a cap level that is
    not finite > 0, or below K^2 (VarSwapTerms refuses cap_multiple < 1 alike; a cap of K^2, the
    cap_multiple 1 boundary, is allowed); None or non-numeric input.

Sources: SPEC_variance_swaps §3.2, §3.8, §6.1, §9; specs/COMPONENT_CATALOG.md VS.C02, VS.C13;
    ERRATA verified claims VS1, VS2, VS14 (spec claim labels); Phase 5 interface contract §0.1 R1,
    §0.2 D-inf, §0.3 V8, V13, §4.2, §4.6. Tag [M].

Limitations
    The capped payoff is the contractual expiry payoff only; pricing a capped swap before expiry
    needs a vol-of-vol model (deferred to P7; ``mark_variance_swap`` returns NaN with a
    diagnostic). ``allow_small_strike`` is a keyword-only addition to the contract signatures
    (the V8 guard applied to the kernels as well as to ``VarSwapTerms``).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .._util.arrays import all_scalar, to_output
from .conventions import _numeric, _short, _strike_array

__all__ = [
    "vega_to_variance_notional", "variance_to_vega_notional", "payoff", "tangent_payoff",
    "linearization_gap",
]


def _realized(s: Any) -> np.ndarray:
    a = _numeric(s, "realized_vol_pts", allow_nan=False)
    if not (a >= 0.0).all():
        raise ValueError(f"realized_vol_pts must be >= 0 (vol points), got {_short(s)}")
    return a


def _out(x: np.ndarray, *inputs: Any) -> Any:
    return to_output(x, all_scalar(*inputs))


def vega_to_variance_notional(notional_vega: Any, strike_vol_pts: Any, *,
                              allow_small_strike: bool = False) -> Any:
    """N_var = N_vega / (2 K): currency per var pt from currency per vol pt (R1)."""
    nv = _numeric(notional_vega, "notional_vega", allow_nan=False)
    k = _strike_array(strike_vol_pts, allow_small_strike=allow_small_strike)
    return _out(nv / (2.0 * k), notional_vega, strike_vol_pts)


def variance_to_vega_notional(notional_variance: Any, strike_vol_pts: Any, *,
                              allow_small_strike: bool = False) -> Any:
    """N_vega = 2 K N_var: currency per vol pt from currency per var pt (R1)."""
    nv = _numeric(notional_variance, "notional_variance", allow_nan=False)
    k = _strike_array(strike_vol_pts, allow_small_strike=allow_small_strike)
    return _out(2.0 * k * nv, notional_variance, strike_vol_pts)


def payoff(realized_vol_pts: Any, *, strike_vol_pts: Any, notional_variance: Any,
           cap_level_var_pts: Any = None, allow_small_strike: bool = False) -> Any:
    """Expiry payoff N_var (min(sigma_R^2, cap) - K^2) in currency (cap None -> uncapped; R1)."""
    s = _realized(realized_vol_pts)
    k = _strike_array(strike_vol_pts, allow_small_strike=allow_small_strike)
    nv = _numeric(notional_variance, "notional_variance", allow_nan=False)
    s2 = s * s
    k2 = k * k
    if cap_level_var_pts is not None:
        cap = _numeric(cap_level_var_pts, "cap_level_var_pts", allow_nan=False)
        if not (cap > 0.0).all():
            raise ValueError("cap_level_var_pts must be > 0 (var pts), got "
                             f"{_short(cap_level_var_pts)}")
        if not np.all(cap >= k2):          # elementwise under broadcasting (R2-VS-07b)
            raise ValueError("cap_level_var_pts must be >= strike_vol_pts^2 (var pts; the cap is "
                             "(cap_multiple K)^2 with cap_multiple >= 1, as in VarSwapTerms): a lower "
                             f"cap makes a long that always loses, got {_short(cap_level_var_pts)} "
                             f"for strike_vol_pts {_short(strike_vol_pts)}")
        s2 = np.minimum(s2, cap)
    return _out(nv * (s2 - k2), realized_vol_pts, strike_vol_pts, notional_variance,
                cap_level_var_pts)


def tangent_payoff(realized_vol_pts: Any, *, strike_vol_pts: Any, notional_variance: Any,
                   allow_small_strike: bool = False) -> Any:
    """Vega-notional linearization N_vega (sigma_R - K), N_vega = 2 K N_var (currency; R1)."""
    s = _realized(realized_vol_pts)
    k = _strike_array(strike_vol_pts, allow_small_strike=allow_small_strike)
    nv = _numeric(notional_variance, "notional_variance", allow_nan=False)
    return _out(2.0 * k * nv * (s - k), realized_vol_pts, strike_vol_pts, notional_variance)


def linearization_gap(realized_vol_pts: Any, *, strike_vol_pts: Any, notional_variance: Any,
                      allow_small_strike: bool = False) -> Any:
    """Exact payoff minus tangent, N_var (sigma_R - K)^2, computed directly (currency; R1)."""
    s = _realized(realized_vol_pts)
    k = _strike_array(strike_vol_pts, allow_small_strike=allow_small_strike)
    nv = _numeric(notional_variance, "notional_variance", allow_nan=False)
    d = s - k
    return _out(nv * (d * d), realized_vol_pts, strike_vol_pts, notional_variance)
