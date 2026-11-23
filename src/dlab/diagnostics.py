"""Model-free rational-bounds checks on a European strike ladder (Merton 1973, Part I).

Purpose
    Distribution-free no-arbitrage invariants that any rational model output or market mark of
    EUROPEAN options on one underlying and one expiry must satisfy (core-concepts.md §5). Run
    against every model, every calibration and, later, live chain snapshots.

Checks (A = S e^{-qT}, B(K) = K e^{-rT}; strikes sorted ascending, K_1 < ... < K_n)
    needs S and T:
        call_lower_bound   C >= max(0, A - B)          call_upper_bound   C <= A
        put_lower_bound    P >= max(0, B - A)          european_put_call_parity
                           |C - P - (A - B)| <= max(tol, 1e-6 S)   (carry-aware, ERRATA ME-15)
    needs T:
        call_strike_slope  dC/dK >= -e^{-rT}           put_strike_slope   dP/dK <= e^{-rT}
        put_upper_bound    P <= K e^{-rT}
    model-free (no S, no T):
        call_monotone      dC/dK <= 0                  put_monotone       dP/dK >= 0
        call_convex        slope_{i+1} - slope_i >= 0  put_convex         (same for puts)
    with divided-difference slopes slope_i = (C_{i+1} - C_i) / (K_{i+1} - K_i). Convexity is the
    lambda-form of Merton's butterfly condition and is correct on NON-UNIFORM strikes
    (ERRATA ME-11: the old np.diff(C, 2) check flagged the arbitrage-free BSM chain
    K = [80, 81, 100, 101, 130] and missed real butterflies on uneven ladders).

Tolerance semantics (one ``tol``, default 1e-8, absolute)
    * price-level checks (bounds) compare in currency: C >= bound - tol, C <= bound + tol;
    * slope checks compare divided differences (currency per unit of strike, dimensionless):
      dC/dK <= tol, dC/dK >= -e^{-rT} - tol;
    * convexity compares the change in consecutive slopes (dimensionless): >= -tol;
    * parity uses max(tol, 1e-6 S) in currency.

Inputs
    S and T are optional (``None``; a NaN is treated the same). Checks that need a missing input
    are not run and are listed under ``checks_skipped`` (omitting them used to produce false
    violations against NaN). ValueError for duplicate or non-finite strikes, price arrays whose
    length differs from K, a non-1-D K, S < 0 or T < 0.

Returns
    {'passed': bool, 'violations': [names], 'checks_run': [names], 'checks_skipped': [names]}

Sources: Merton (1973) "Theory of Rational Option Pricing", Theorems 1-3, 8-9 and the convexity
    corollary; SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §6.2 (B3, B7, B10 convexity, B16 parity);
    ERRATA ME-11 (divided-difference convexity), ME-15 (carry term in parity),
    ME-09 / ME-14 (dividend-adjusted American brackets, deferred to plan Phase 5).

Limitations
    * European options only. American marks on dividend-paying underlyings legitimately violate
      the European put upper bound and parity; the dividend-adjusted American bracket
      F - S + K P(T) <= G <= F - S e^{-qT} + K (ERRATA ME-09, ME-14) and the full B1-B21
      ``BoundsReport`` battery are plan Phase 5. Do not run this report on American chains.
    * A NaN price makes every check that touches it report a violation (comparisons with NaN are
      False): missing marks are visible, but as violations, not as a separate status.
    * One absolute ``tol`` for all checks; no bid/ask-aware or relative tolerances, no Monte Carlo
      standard-error bands (Phase 5).
    * The parity floor 1e-6 S is fixed and absolute.
"""
from __future__ import annotations

import numpy as np

from ._util.validate import check_lognormal_inputs

__all__ = ["rational_bounds_report"]


def _supplied(x) -> bool:
    return x is not None and not np.isnan(float(x))


def rational_bounds_report(
    K: np.ndarray,
    call_prices: np.ndarray | None = None,
    put_prices: np.ndarray | None = None,
    S: float | None = None,
    T: float | None = None,
    r: float = 0.0,
    q: float = 0.0,
    tol: float = 1e-8,
) -> dict:
    """Check European no-arbitrage invariants across one strike ladder (any order).

    S and T are optional: checks that need them are skipped (listed under ``checks_skipped``)
    when they are ``None`` or NaN. See the module docstring for each check, which inputs it
    needs and the units of ``tol``.

    Returns {'passed': bool, 'violations': [...], 'checks_run': [...], 'checks_skipped': [...]}.
    """
    K = np.asarray(K, dtype=float)
    if K.ndim != 1:
        raise ValueError("K must be a 1-D array of strikes")
    if not np.all(np.isfinite(K)):
        raise ValueError("strikes must be finite")
    order = np.argsort(K, kind="stable")
    K = K[order]
    dK = np.diff(K)
    if np.any(dK == 0.0):
        dup = np.unique(K[1:][dK == 0.0])
        raise ValueError(f"duplicate strikes {dup.tolist()}: aggregate or drop duplicate quotes first")

    def _prices(x, name):
        if x is None:
            return None
        a = np.asarray(x, dtype=float)
        if a.shape != (K.size,):
            raise ValueError(f"{name} must have the same length as K ({K.size}), got shape {a.shape}")
        return a[order]

    C = _prices(call_prices, "call_prices")
    P = _prices(put_prices, "put_prices")

    has_S, has_T = _supplied(S), _supplied(T)
    check_lognormal_inputs(S=S if has_S else None, T=T if has_T else None)
    S_ = float(S) if has_S else np.nan
    T_ = float(T) if has_T else np.nan
    df_r, df_q = np.exp(-r * T_), np.exp(-q * T_)

    violations: list[str] = []
    checks: list[str] = []
    skipped: list[str] = []

    def _check(name, needs_S, needs_T, ok_fn):
        if (needs_S and not has_S) or (needs_T and not has_T):
            skipped.append(name)
            return
        checks.append(name)
        if not bool(ok_fn()):
            violations.append(name)

    if C is not None:
        _check("call_lower_bound C >= max(0, S e^-qT - K e^-rT)", True, True,
               lambda: np.all(C >= np.maximum(S_ * df_q - K * df_r, 0.0) - tol))
        _check("call_upper_bound C <= S e^-qT", True, True, lambda: np.all(C <= S_ * df_q + tol))
        if K.size >= 2:
            dCdK = np.diff(C) / dK
            _check("call_monotone_decreasing_in_K", False, False, lambda: np.all(dCdK <= tol))
            _check("call_strike_slope >= -e^-rT", False, True, lambda: np.all(dCdK >= -df_r - tol))
        if K.size >= 3:
            _check("call_convex_in_K (no butterfly arb)", False, False,
                   lambda: np.all(np.diff(dCdK) >= -tol))
    if P is not None:
        _check("put_lower_bound P >= max(0, K e^-rT - S e^-qT)", True, True,
               lambda: np.all(P >= np.maximum(K * df_r - S_ * df_q, 0.0) - tol))
        _check("put_upper_bound P <= K e^-rT", False, True, lambda: np.all(P <= K * df_r + tol))
        if K.size >= 2:
            dPdK = np.diff(P) / dK
            _check("put_monotone_increasing_in_K", False, False, lambda: np.all(dPdK >= -tol))
            _check("put_strike_slope <= e^-rT", False, True, lambda: np.all(dPdK <= df_r + tol))
        if K.size >= 3:
            _check("put_convex_in_K", False, False, lambda: np.all(np.diff(dPdK) >= -tol))
    if C is not None and P is not None:
        _check("european_put_call_parity", True, True,
               lambda: np.all(np.abs(C - P - (S_ * df_q - K * df_r)) <= max(tol, 1e-6 * S_)))

    return {"passed": not violations, "violations": violations, "checks_run": checks,
            "checks_skipped": skipped}
